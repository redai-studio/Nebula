//! Completion acknowledgements and WORK_CLOSE reconciliation for PIC reservations.

use std::sync::{Arc, Mutex};

use anyhow::Result;
use futures::StreamExt;
use serde::Deserialize;
use tokio::sync::OwnedSemaphorePermit;

use dynamo_runtime::{
    pipeline::{
        AsyncEngine, AsyncEngineContextProvider, Context, ManyOut, PushRouter, ResponseStream,
        RouterMode, SingleIn, async_trait,
    },
    protocols::annotated::Annotated,
};

use dynamo_llm::{discovery::ModelManager, protocols::common::llm_backend::LLMEngineOutput};

use super::{
    PIC_WORK_CLOSE_ATTEMPT_TIMEOUT, PIC_WORK_CLOSE_RETRY_DELAY,
    dynamic_cache::{CacheFeedback, DynamicCacheController},
    policy::{CloseResult, PicRouteState},
};

use super::integration::{PicPrefillPlugin, PrefillStateExt};
pub(crate) use dynamo_llm::kv_router::extension::PREFILL_OBSERVER_KEY as PIC_COMBINE_RECONCILE_KEY;
use dynamo_llm::kv_router::extension::PrefillResponseObserver;
#[cfg(test)]
use dynamo_llm::kv_router::extension::{BindingState, PrefillState};

pub(crate) use nebula_core::protocol::pic_scatter_handle_leaf;
use nebula_core::protocol::{PicComputeDone, PicWorkCloseAck};

pub(super) struct PicWorkClose {
    payload: serde_json::Value,
    expected_completion: PicComputeDone,
    route: Arc<Mutex<PicRouteState>>,
    generate_client: dynamo_runtime::component::Client,
    pub(super) cache: Option<Arc<DynamicCacheController>>,
    pub(super) home_permit: Option<OwnedSemaphorePermit>,
}

impl PicWorkClose {
    #[expect(clippy::too_many_arguments)]
    pub(super) fn new(
        model: String,
        namespace: String,
        router_connection_id: u64,
        generation: u64,
        reservation_id: u64,
        worker_instance_id: u64,
        closed_frontier: u64,
        route: Arc<Mutex<PicRouteState>>,
        generate_client: dynamo_runtime::component::Client,
    ) -> Self {
        let expected_completion = PicComputeDone {
            version: 1,
            op: "compute_done".to_string(),
            model,
            namespace,
            router_connection_id,
            generation,
            reservation_id,
            worker_instance_id,
        };
        let mut payload = serde_json::to_value(&expected_completion)
            .expect("PIC completion identity is serializable");
        payload["op"] = serde_json::json!("work_close");
        payload["closed_frontier"] = serde_json::json!(closed_frontier);
        Self {
            payload,
            expected_completion,
            route,
            generate_client,
            cache: None,
            home_permit: None,
        }
    }

    fn worker_is_raw(&self) -> bool {
        self.generate_client
            .instances()
            .iter()
            .any(|instance| instance.id() == self.expected_completion.worker_instance_id)
    }

    fn close_once_for_worker(&self, completion: Option<&serde_json::Value>) {
        close_with_feedback(&self.route, &self.expected_completion, || {
            if let Some(completion) = completion {
                sample_cache_feedback(completion, self.cache.as_deref());
            }
        });
    }

    async fn consume_ack_stream(&self, stream: &mut ManyOut<Annotated<PicWorkCloseAck>>) -> bool {
        let Some(first) = stream.next().await else {
            return false;
        };
        if first.is_error() {
            return false;
        }
        let Some(ack) = first.data else {
            return false;
        };
        if stream.next().await.is_some() || !ack.success {
            return false;
        }
        match ack.status.as_str() {
            "no_work_fenced" => {
                self.close_once_for_worker(None);
                true
            }
            "completed" => {
                let Some(completion) = ack.completion.as_ref() else {
                    return false;
                };
                let Ok(done) = PicComputeDone::deserialize(completion) else {
                    return false;
                };
                if done != self.expected_completion {
                    return false;
                }
                self.close_once_for_worker(Some(completion));
                true
            }
            "running" => false,
            _ => false,
        }
    }

    async fn reconcile(self) {
        let router = loop {
            if !self.worker_is_raw() {
                self.close_once_for_worker(None);
                return;
            }
            let build = async {
                let component = self
                    .generate_client
                    .endpoint
                    .component()
                    .namespace()
                    .component("backend")?;
                let control_endpoint = component
                    .endpoint(pic_scatter_handle_leaf(&self.expected_completion.namespace));
                let client = control_endpoint.client().await?;
                PushRouter::<serde_json::Value, Annotated<PicWorkCloseAck>>::from_client_no_fault_detection(
                    client,
                    RouterMode::RoundRobin,
                )
                .await
            };
            match tokio::time::timeout(PIC_WORK_CLOSE_ATTEMPT_TIMEOUT, build).await {
                Ok(Ok(router)) => break router,
                Ok(Err(error)) => {
                    tracing::warn!(error = %error, "PIC WORK_CLOSE client unavailable; retrying")
                }
                Err(_) => tracing::warn!("PIC WORK_CLOSE client setup timed out; retrying"),
            }
            tokio::time::sleep(PIC_WORK_CLOSE_RETRY_DELAY).await;
        };

        loop {
            if !self.worker_is_raw() {
                self.close_once_for_worker(None);
                return;
            }
            let attempt = async {
                let mut stream = router
                    .direct(
                        Context::new(self.payload.clone()),
                        self.expected_completion.worker_instance_id,
                    )
                    .await?;
                Ok::<bool, anyhow::Error>(self.consume_ack_stream(&mut stream).await)
            };
            match tokio::time::timeout(PIC_WORK_CLOSE_ATTEMPT_TIMEOUT, attempt).await {
                Ok(Ok(true)) => return,
                Ok(Ok(false)) => {}
                Ok(Err(error)) => {
                    tracing::warn!(error = %error, "PIC WORK_CLOSE RPC failed; retrying")
                }
                Err(_) => tracing::warn!("PIC WORK_CLOSE attempt timed out; retrying"),
            }
            tokio::time::sleep(PIC_WORK_CLOSE_RETRY_DELAY).await;
        }
    }

    pub(super) fn spawn(self) {
        tokio::spawn(self.reconcile());
    }
}

fn close_with_feedback(
    route: &Mutex<PicRouteState>,
    done: &PicComputeDone,
    sample: impl FnOnce(),
) -> (CloseResult, u64) {
    let (result, frontier) = {
        let mut route = route
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let result = route.close_once_for_worker(
            done.generation,
            done.reservation_id,
            done.worker_instance_id,
        );
        (result, route.frontier())
    };
    if result == CloseResult::Applied {
        sample();
    }
    (result, frontier)
}

fn sample_cache_feedback(completion: &serde_json::Value, cache: Option<&DynamicCacheController>) {
    let Some((cache, feedback)) = cache.zip(completion.get("cache_feedback")) else {
        return;
    };
    match CacheFeedback::deserialize(feedback) {
        Ok(feedback) => {
            cache.apply_feedback(feedback);
        }
        Err(error) => {
            tracing::warn!(%error, "invalid PIC cache feedback; completion remains acknowledged")
        }
    }
}

pub(crate) struct PicCombineReconcileGuard(Option<PicWorkClose>);

impl PicCombineReconcileGuard {
    pub(super) fn new(work: PicWorkClose) -> Self {
        Self(Some(work))
    }
}

impl PrefillResponseObserver for PicCombineReconcileGuard {
    fn observe_application_output(&mut self, output: &Annotated<LLMEngineOutput>) -> bool {
        if output.is_error()
            || output
                .data
                .as_ref()
                .and_then(|data| data.disaggregated_params.as_ref())
                .is_none()
        {
            return false;
        }
        true
    }

    fn on_prefill_complete(&mut self) {
        self.0.take();
    }
}

impl Drop for PicCombineReconcileGuard {
    fn drop(&mut self) {
        if let Some(work) = self.0.take() {
            work.spawn();
        }
    }
}

pub(crate) use nebula_core::protocol::PicLoadAck;

pub(crate) struct PicLoadEngine {
    model_manager: Arc<ModelManager>,
    router_connection_id: u64,
    namespace: String,
}

impl PicLoadEngine {
    pub(crate) fn new(
        model_manager: Arc<ModelManager>,
        router_connection_id: u64,
        namespace: String,
    ) -> Self {
        Self {
            model_manager,
            router_connection_id,
            namespace,
        }
    }

    fn invalid() -> PicLoadAck {
        PicLoadAck {
            success: true,
            status: "invalid".to_string(),
            closed_frontier: 0,
        }
    }

    fn acknowledge(&self, payload: serde_json::Value) -> PicLoadAck {
        let Ok(done) = PicComputeDone::deserialize(&payload) else {
            return Self::invalid();
        };
        if done.version != 1
            || done.op != "compute_done"
            || done.namespace != self.namespace
            || done.router_connection_id != self.router_connection_id
        {
            return Self::invalid();
        }
        let Some(model) = self.model_manager.get_model(&done.model) else {
            return Self::invalid();
        };
        let mut states = model
            .worker_sets()
            .into_iter()
            .filter(|workers| workers.namespace() == done.namespace)
            .filter_map(|workers| {
                let router = workers.prefill_router.as_ref()?;
                let state: Arc<dyn std::any::Any + Send + Sync> = router.extension_state()?;
                Some((
                    state.downcast::<PicPrefillPlugin>().ok()?.route_state.clone(),
                    router.pic_dynamic_cache(),
                ))
            })
            .collect::<Vec<_>>();
        let Some(index) = states
            .iter()
            .position(|(state, _)| state.lock().unwrap().generation() == done.generation)
            .or_else(|| (!states.is_empty()).then_some(0))
        else {
            return Self::invalid();
        };
        let (route_state, cache) = states.swap_remove(index);
        let (result, closed_frontier) = close_with_feedback(&route_state, &done, || {
            sample_cache_feedback(&payload, cache.as_deref());
        });
        PicLoadAck {
            success: true,
            status: match result {
                CloseResult::Applied => "applied",
                CloseResult::Duplicate => "duplicate",
                CloseResult::StaleGeneration => "stale_generation",
                CloseResult::Invalid => "invalid",
            }
            .to_string(),
            closed_frontier,
        }
    }
}

#[async_trait]
impl AsyncEngine<SingleIn<serde_json::Value>, ManyOut<Annotated<PicLoadAck>>, anyhow::Error>
    for PicLoadEngine
{
    async fn generate(
        &self,
        request: SingleIn<serde_json::Value>,
    ) -> Result<ManyOut<Annotated<PicLoadAck>>> {
        let (payload, context) = request.into_parts();
        let items = match payload {
            serde_json::Value::Array(items) => items,
            item => vec![item],
        };
        let acks: Vec<_> = items
            .into_iter()
            .map(|item| Annotated::from_data(self.acknowledge(item)))
            .collect();
        let response = futures::stream::iter(acks);
        Ok(ResponseStream::new(Box::pin(response), context.context()))
    }
}

#[cfg(test)]
pub(super) mod tests {
    use super::*;
    use dynamo_llm::discovery::WorkerSet;
    use dynamo_llm::kv_router::PrefillRouter;
    use dynamo_llm::model_card::ModelDeploymentCard;
    use dynamo_runtime::{DistributedRuntime, Runtime, distributed::DistributedConfig};
    use futures::stream;

    pub(in crate::scatter_router) async fn generate_client(
        name: &str,
    ) -> dynamo_runtime::component::Client {
        let runtime = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(runtime, DistributedConfig::process_local())
            .await
            .unwrap();
        drt.namespace(format!("test-ns-{name}"))
            .unwrap()
            .component("prefill")
            .unwrap()
            .endpoint("generate")
            .client()
            .await
            .unwrap()
    }

    async fn work_close_fixture(
        name: &str,
        worker: u64,
        tokens: u64,
    ) -> (PicWorkClose, Arc<Mutex<PicRouteState>>, u64, u64) {
        let route = Arc::new(Mutex::new(PicRouteState::new()));
        let (generation, reservation_id) = {
            let mut route = route.lock().unwrap();
            let generation = route.generation();
            let reservation_id = route.reserve(worker, tokens);
            (generation, reservation_id)
        };
        let work = PicWorkClose::new(
            "test-model".to_string(),
            format!("test-ns-{name}"),
            41,
            generation,
            reservation_id,
            worker,
            0,
            route.clone(),
            generate_client(name).await,
        );
        (work, route, generation, reservation_id)
    }

    fn completion(
        namespace: &str,
        generation: u64,
        reservation_id: u64,
        worker_instance_id: u64,
    ) -> serde_json::Value {
        serde_json::to_value(PicComputeDone {
            version: 1,
            op: "compute_done".to_string(),
            model: "test-model".to_string(),
            namespace: namespace.to_string(),
            router_connection_id: 41,
            generation,
            reservation_id,
            worker_instance_id,
        })
        .unwrap()
    }

    fn ack_stream(items: Vec<Annotated<PicWorkCloseAck>>) -> ManyOut<Annotated<PicWorkCloseAck>> {
        ResponseStream::new(Box::pin(stream::iter(items)), Context::new(()).context())
    }

    fn fixture() -> (PicLoadEngine, Arc<Mutex<PicRouteState>>, u64) {
        let manager = Arc::new(ModelManager::new());
        crate::register();
        let prefill = PrefillRouter::disabled(manager.clone(), RouterMode::RoundRobin, None);
        let state = prefill.pic_route_state();
        let generation = state.lock().unwrap().generation();
        let mut worker_set = WorkerSet::new(
            "test-ns".to_string(),
            "test-checksum".to_string(),
            ModelDeploymentCard::default(),
        );
        worker_set.prefill_router = Some(prefill);
        manager.add_worker_set("test-model", "test-ns:chat", worker_set);
        (
            PicLoadEngine::new(manager, 41, "test-ns".to_string()),
            state,
            generation,
        )
    }

    fn compute_done(
        generation: u64,
        reservation_id: u64,
        worker_instance_id: u64,
    ) -> serde_json::Value {
        serde_json::json!({
            "version": 1,
            "op": "compute_done",
            "model": "test-model",
            "namespace": "test-ns",
            "router_connection_id": 41,
            "generation": generation,
            "reservation_id": reservation_id,
            "worker_instance_id": worker_instance_id,
        })
    }

    async fn pic_load_ack(engine: &PicLoadEngine, payload: serde_json::Value) -> PicLoadAck {
        let stream = AsyncEngine::generate(engine, Context::new(payload))
            .await
            .expect("semantic input always produces an application ACK");
        let responses: Vec<_> = stream.collect().await;
        assert_eq!(responses.len(), 1, "one ACK followed by EOF");
        responses
            .into_iter()
            .next()
            .and_then(|response| response.data)
            .expect("ACK data")
    }

    async fn pic_load_acks(engine: &PicLoadEngine, payload: serde_json::Value) -> Vec<PicLoadAck> {
        AsyncEngine::generate(engine, Context::new(payload))
            .await
            .expect("semantic input always produces application ACKs")
            .filter_map(|response| async move { response.data })
            .collect()
            .await
    }

    #[test]
    fn namespace_qualified_pic_route_is_distinct_and_consistent() {
        assert_eq!(
            pic_scatter_handle_leaf("tenant-a_1"),
            "pic_scatter_handle_tenant-a_1"
        );
        assert_ne!(
            pic_scatter_handle_leaf("tenant-a_1"),
            pic_scatter_handle_leaf("tenant-b")
        );
    }

    #[tokio::test]
    async fn compute_done_applies_then_duplicate_acks() {
        let (engine, state, generation) = fixture();
        let reservation_id = state.lock().unwrap().reserve(7, 11);

        let applied = pic_load_ack(&engine, compute_done(generation, reservation_id, 7)).await;
        assert!(applied.success);
        assert_eq!(applied.status, "applied");
        assert_eq!(applied.closed_frontier, reservation_id);
        assert_eq!(state.lock().unwrap().load(7), 0);

        let duplicate = pic_load_ack(&engine, compute_done(generation, reservation_id, 7)).await;
        assert!(duplicate.success);
        assert_eq!(duplicate.status, "duplicate");
        assert_eq!(duplicate.closed_frontier, reservation_id);
        assert_eq!(state.lock().unwrap().load(7), 0);
    }

    #[tokio::test]
    async fn compute_done_batch_preserves_input_ack_order() {
        let (engine, state, generation) = fixture();
        let first = state.lock().unwrap().reserve(7, 11);
        let second = state.lock().unwrap().reserve(8, 13);

        let acks = pic_load_acks(
            &engine,
            serde_json::json!([
                compute_done(generation, first, 7),
                {"version": 1, "op": "compute_done"},
                compute_done(generation, second, 8),
            ]),
        )
        .await;

        assert_eq!(acks.len(), 3);
        assert_eq!(acks[0].status, "applied");
        assert_eq!(acks[0].closed_frontier, first);
        assert_eq!(acks[1].status, "invalid");
        assert_eq!(acks[1].closed_frontier, 0);
        assert_eq!(acks[2].status, "applied");
        assert_eq!(acks[2].closed_frontier, second);
        assert_eq!(state.lock().unwrap().load(7), 0);
        assert_eq!(state.lock().unwrap().load(8), 0);
    }

    #[tokio::test]
    async fn compute_done_rejects_wrong_worker_unknown_scope_and_stale_generation() {
        let (engine, state, generation) = fixture();
        let reservation_id = state.lock().unwrap().reserve(7, 11);

        let wrong_worker = pic_load_ack(&engine, compute_done(generation, reservation_id, 8)).await;
        assert!(wrong_worker.success);
        assert_eq!(wrong_worker.status, "invalid");
        assert_eq!(state.lock().unwrap().load(7), 11);

        let mut unknown_scope = compute_done(generation, reservation_id, 7);
        unknown_scope["model"] = serde_json::json!("missing-model");
        let unknown_scope = pic_load_ack(&engine, unknown_scope).await;
        assert!(unknown_scope.success);
        assert_eq!(unknown_scope.status, "invalid");
        assert_eq!(unknown_scope.closed_frontier, 0);

        let mut wrong_namespace = compute_done(generation, reservation_id, 7);
        wrong_namespace["namespace"] = serde_json::json!("other-ns");
        assert_eq!(
            pic_load_ack(&engine, wrong_namespace).await.status,
            "invalid"
        );

        let mut wrong_router = compute_done(generation, reservation_id, 7);
        wrong_router["router_connection_id"] = serde_json::json!(42);
        assert_eq!(pic_load_ack(&engine, wrong_router).await.status, "invalid");

        let malformed = serde_json::json!({"version": 1, "op": "compute_done"});
        assert_eq!(pic_load_ack(&engine, malformed).await.status, "invalid");

        let mut wrong_version = compute_done(generation, reservation_id, 7);
        wrong_version["version"] = serde_json::json!(2);
        assert_eq!(pic_load_ack(&engine, wrong_version).await.status, "invalid");

        let mut wrong_op = compute_done(generation, reservation_id, 7);
        wrong_op["op"] = serde_json::json!("work_close");
        assert_eq!(pic_load_ack(&engine, wrong_op).await.status, "invalid");

        let stale = pic_load_ack(
            &engine,
            compute_done(generation.checked_add(1).unwrap(), reservation_id, 7),
        )
        .await;
        assert_eq!(stale.status, "stale_generation");
        assert_eq!(state.lock().unwrap().load(7), 11);
    }

    #[tokio::test]
    async fn work_close_completed_closes_once() {
        let (work, route, generation, reservation_id) =
            work_close_fixture("completed", 7, 11).await;
        assert_eq!(
            work.payload,
            serde_json::json!({
                "version": 1,
                "op": "work_close",
                "model": "test-model",
                "namespace": "test-ns-completed",
                "router_connection_id": 41,
                "generation": generation,
                "reservation_id": reservation_id,
                "worker_instance_id": 7,
                "closed_frontier": 0,
            }),
        );
        let ack = PicWorkCloseAck {
            success: true,
            status: "completed".to_string(),
            completion: Some(completion(
                "test-ns-completed",
                generation,
                reservation_id,
                7,
            )),
        };

        let mut first = ack_stream(vec![Annotated::from_data(ack.clone())]);
        assert!(work.consume_ack_stream(&mut first).await);
        assert_eq!(route.lock().unwrap().load(7), 0);

        let mut duplicate = ack_stream(vec![Annotated::from_data(ack)]);
        assert!(work.consume_ack_stream(&mut duplicate).await);
        assert_eq!(route.lock().unwrap().load(7), 0);

        let (fenced_work, fenced_route, _, _) = work_close_fixture("fenced", 8, 13).await;
        let mut fenced = ack_stream(vec![Annotated::from_data(PicWorkCloseAck {
            success: true,
            status: "no_work_fenced".to_string(),
            completion: None,
        })]);
        assert!(fenced_work.consume_ack_stream(&mut fenced).await);
        assert_eq!(fenced_route.lock().unwrap().load(8), 0);
    }

    #[tokio::test]
    async fn work_close_rejects_mismatched_completion_and_extra_ack() {
        let (mut work, route, generation, reservation_id) = work_close_fixture("mismatch", 7, 11).await;
        let sem = Arc::new(tokio::sync::Semaphore::new(1));
        work.home_permit = Some(sem.clone().acquire_owned().await.unwrap());
        let mut wrong = completion("test-ns-mismatch", generation, reservation_id, 7);
        wrong["worker_instance_id"] = serde_json::json!(8);
        let mut mismatched = ack_stream(vec![Annotated::from_data(PicWorkCloseAck {
            success: true,
            status: "completed".to_string(),
            completion: Some(wrong),
        })]);
        assert!(!work.consume_ack_stream(&mut mismatched).await);
        assert_eq!(route.lock().unwrap().load(7), 11);

        let ack = PicWorkCloseAck {
            success: true,
            status: "no_work_fenced".to_string(),
            completion: None,
        };
        let mut extra = ack_stream(vec![
            Annotated::from_data(ack.clone()),
            Annotated::from_data(ack),
        ]);
        assert!(!work.consume_ack_stream(&mut extra).await);
        assert_eq!(route.lock().unwrap().load(7), 11);

        for ack in [
            PicWorkCloseAck {
                success: false,
                status: "no_work_fenced".to_string(),
                completion: None,
            },
            PicWorkCloseAck {
                success: true,
                status: "running".to_string(),
                completion: None,
            },
            PicWorkCloseAck {
                success: true,
                status: "unknown".to_string(),
                completion: None,
            },
        ] {
            let mut retry = ack_stream(vec![Annotated::from_data(ack)]);
            assert!(!work.consume_ack_stream(&mut retry).await);
            assert_eq!(sem.available_permits(), 0);
        }
        let mut eof = ack_stream(vec![]);
        assert!(!work.consume_ack_stream(&mut eof).await);
        let mut malformed = ack_stream(vec![Annotated::from_error(
            "malformed WORK_CLOSE response".to_string(),
        )]);
        assert!(!work.consume_ack_stream(&mut malformed).await);
        assert_eq!(route.lock().unwrap().load(7), 11);
        assert_eq!(sem.available_permits(), 0);
        let mut fenced = ack_stream(vec![Annotated::from_data(PicWorkCloseAck {
            success: true,
            status: "no_work_fenced".into(),
            completion: None,
        })]);
        assert!(work.consume_ack_stream(&mut fenced).await);
        drop(work);
        assert_eq!(sem.available_permits(), 1);
    }

    struct CachePrefillRouter {
        route: Arc<Mutex<PicRouteState>>,
        cache: Arc<DynamicCacheController>,
    }

    impl dynamo_llm::kv_router::prefill_router::PrefillRouterLifecycle for CachePrefillRouter {
        fn set_target(&self, _: Option<dynamo_llm::discovery::WorkerSetTarget>) {}

        fn extension_state(&self) -> Option<Arc<dyn PrefillState>> {
            Some(Arc::new(PicPrefillPlugin {
                route_state: self.route.clone(),
                prune_config: Default::default(),
            }))
        }
        fn binding_state(&self) -> Option<BindingState> {
            Some(self.cache.clone())
        }
    }

    fn fixture_with_cache(
        cache: Arc<DynamicCacheController>,
    ) -> (PicLoadEngine, Arc<Mutex<PicRouteState>>, u64) {
        let manager = Arc::new(ModelManager::new());
        let state = Arc::new(Mutex::new(PicRouteState::new()));
        let generation = state.lock().unwrap().generation();
        let mut workers = WorkerSet::new(
            "test-ns".to_string(),
            "test-cache".to_string(),
            ModelDeploymentCard::default(),
        );
        workers.prefill_router = Some(Arc::new(CachePrefillRouter {
            route: state.clone(),
            cache,
        }));
        manager.add_worker_set("test-model", "test-ns:chat", workers);
        (
            PicLoadEngine::new(manager, 41, "test-ns".to_string()),
            state,
            generation,
        )
    }

    fn with_feedback(mut completion: serde_json::Value) -> serde_json::Value {
        completion["cache_feedback"] = serde_json::json!({
            "prefixes": [[11, 4]], "pc_end": 0, "segments": [[0, 4]],
            "known_prefixes": [11],
            "hashes": [21], "resident": [true], "remember_pic": false,
        });
        completion
    }

    fn seed_checkpoint(
        cache: &DynamicCacheController,
        updates: &tokio::sync::watch::Receiver<(u64, f64)>,
    ) {
        let mut feedback = with_feedback(serde_json::json!({}))["cache_feedback"].clone();
        feedback["pc_end"] = serde_json::json!(4);
        assert!(cache.apply_feedback(serde_json::from_value(feedback).unwrap()));
        assert!(!updates.has_changed().unwrap());
    }

    #[tokio::test]
    async fn direct_and_work_close_feedback_sample_only_the_first_applied_completion() {
        for direct_first in [true, false] {
            let (cache, mut updates) = DynamicCacheController::test_controller();
            seed_checkpoint(&cache, &updates);
            let (engine, route, generation) = fixture_with_cache(cache.clone());
            let id = route.lock().unwrap().reserve(7, 11);
            let mut work = PicWorkClose::new(
                "test-model".to_string(),
                "test-ns".to_string(),
                41,
                generation,
                id,
                7,
                0,
                route.clone(),
                generate_client("feedback-race").await,
            );
            work.cache = Some(cache.clone());
            let payload = with_feedback(compute_done(generation, id, 7));
            let ack = PicWorkCloseAck {
                success: true,
                status: "completed".to_string(),
                completion: Some(payload.clone()),
            };
            if direct_first {
                assert_eq!(engine.acknowledge(payload.clone()).status, "applied");
            } else {
                assert!(
                    work.consume_ack_stream(&mut ack_stream(vec![Annotated::from_data(
                        ack.clone()
                    )]))
                    .await
                );
            }
            assert!(updates.has_changed().unwrap());
            updates.borrow_and_update();
            // Re-arm a real loss: an erroneous second sample must change p,
            // rather than hide behind quiet notifications for an empty window.
            seed_checkpoint(&cache, &updates);
            if direct_first {
                assert!(
                    work.consume_ack_stream(&mut ack_stream(vec![Annotated::from_data(ack)]))
                        .await
                );
            } else {
                assert_eq!(engine.acknowledge(payload).status, "duplicate");
            }
            assert!(!updates.has_changed().unwrap());
            assert_eq!(route.lock().unwrap().load(7), 0);
        }
    }

    #[tokio::test]
    async fn wrong_worker_and_stale_generation_do_not_sample_cache_feedback() {
        let (cache, mut updates) = DynamicCacheController::test_controller();
        seed_checkpoint(&cache, &updates);
        let (engine, route, generation) = fixture_with_cache(cache);
        let id = route.lock().unwrap().reserve(7, 11);
        for (done_generation, worker, expected) in [
            (generation, 8, "invalid"),
            (generation + 1, 7, "stale_generation"),
        ] {
            let ack = engine.acknowledge(with_feedback(compute_done(done_generation, id, worker)));
            assert_eq!(ack.status, expected);
            assert!(!updates.has_changed().unwrap());
            assert_eq!(route.lock().unwrap().load(7), 11);
        }
        assert_eq!(
            engine
                .acknowledge(with_feedback(compute_done(generation, id, 7)))
                .status,
            "applied"
        );
        assert!(updates.has_changed().unwrap());
        updates.borrow_and_update();
    }

    #[tokio::test]
    async fn invalid_cache_feedback_keeps_canonical_completion_and_load_release() {
        let (cache, updates) = DynamicCacheController::test_controller();
        let (engine, route, generation) = fixture_with_cache(cache);
        for invalid in [
            serde_json::json!({"prefixes": "invalid"}),
            serde_json::json!({
                "prefixes": [], "pc_end": 0, "segments": [[0, 4]],
                "hashes": [21], "resident": [], "remember_pic": false,
            }),
        ] {
            let id = route.lock().unwrap().reserve(7, 11);
            let mut payload = compute_done(generation, id, 7);
            payload["cache_feedback"] = invalid;
            let ack = engine.acknowledge(payload);
            assert_eq!(ack.status, "applied");
            assert_eq!(route.lock().unwrap().load(7), 0);
            assert!(!updates.has_changed().unwrap());
        }
    }

    #[tokio::test]
    async fn fenced_and_worker_loss_closures_supply_no_cache_sample() {
        let (cache, updates) = DynamicCacheController::test_controller();
        seed_checkpoint(&cache, &updates);
        let (mut work, route, generation, id) = work_close_fixture("feedback-fenced", 7, 11).await;
        work.cache = Some(cache.clone());
        let mut ack = ack_stream(vec![Annotated::from_data(PicWorkCloseAck {
            success: true,
            status: "no_work_fenced".to_string(),
            completion: Some(with_feedback(
                serde_json::to_value(&work.expected_completion).unwrap(),
            )),
        })]);
        assert!(work.consume_ack_stream(&mut ack).await);
        assert!(!updates.has_changed().unwrap());
        assert_eq!(route.lock().unwrap().load(7), 0);
        let mut lost_work = work;
        let lost_id = route.lock().unwrap().reserve(7, 11);
        lost_work.expected_completion.reservation_id = lost_id;
        lost_work.close_once_for_worker(None);
        assert!(!updates.has_changed().unwrap());
        assert_eq!(route.lock().unwrap().load(7), 0);
        assert_eq!(generation, lost_work.expected_completion.generation);
        assert!(id < lost_id);
    }
}
