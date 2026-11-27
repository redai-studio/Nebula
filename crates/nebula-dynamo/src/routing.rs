//! Dynamo residency discovery and frontend pipeline installation.
use crate::scatter_router::integration::PrefillStateExt;
use crate::scatter_router::{PicPolicy, PicRouteState, ScatterRouter};
use dynamo_llm::kv_router::PrefillRouter;
#[cfg(test)]
use dynamo_runtime::DistributedRuntime;
use dynamo_runtime::{
    component::{Client, Instance},
    pipeline::{Context, PushRouter, RouterMode},
    protocols::annotated::Annotated,
    traits::DistributedRuntimeProvider,
};
use nebula_core::directory::{PicResidencyDirectory, ResidencyOp, Tier};
use std::sync::Arc;
pub(crate) fn pic_policy_for_mode(mode: &str) -> anyhow::Result<PicPolicy> {
    Ok(match mode {
        "pic_scatter_rr" => PicPolicy::ScatterRr,
        "pic_scatter_lpt" => PicPolicy::ScatterLpt,
        "pic_transfer_rr" => PicPolicy::TransferRr,
        "pic_transfer_lpt" => PicPolicy::TransferLpt,
        "pic_transfer_locality" => PicPolicy::TransferLocality,
        "pic_scatter_locality" => PicPolicy::ScatterLocality,
        "pic_dynamic_sched" => PicPolicy::DynamicSched,
        _ => anyhow::bail!("unknown Nebula routing extension {mode:?}"),
    })
}

/// Type of the control-plane query router used for the `pic_resident_segments`
/// endpoint used for residency bootstrap.
type ResidentQueryRouter = PushRouter<serde_json::Value, Annotated<serde_json::Value>>;
const PIC_RESIDENT_QUERY_TIMEOUT: std::time::Duration = std::time::Duration::from_secs(2);

/// Build the RR query router for the prefill component's `pic_resident_segments`
/// control-plane endpoint (fault-detection off — best-effort bootstrap read).
/// `None` if the endpoint/client is unavailable.
async fn pic_resident_query_router(gen_client: &Client) -> Option<ResidentQueryRouter> {
    let client = match gen_client
        .endpoint
        .component()
        .endpoint("pic_resident_segments")
        .client()
        .await
    {
        Ok(c) => c,
        Err(e) => {
            tracing::warn!(error = %e, "PIC: resident-segments client unavailable");
            return None;
        }
    };
    match PushRouter::from_client_no_fault_detection(client, RouterMode::RoundRobin).await {
        Ok(r) => Some(r),
        Err(e) => {
            tracing::warn!(error = %e, "PIC: resident-segments query router unavailable");
            None
        }
    }
}

/// Fetch a single prefill worker's TRUE resident `seg_token_hash` set (with each
/// hash's storage tier) via its `pic_resident_segments` control-plane endpoint.
/// Pure read; bootstrap applies each result as a `Store`. The response's optional
/// `tiers` object (`{hash_str: "device"|"host"}`, the resync ground truth incl.
/// tiers) is overlaid onto each hash; hashes absent from it default to `Device`
/// (legacy engines omit the field). Best-effort — a failed fetch returns empty.
async fn pic_fetch_resident(
    query: &ResidentQueryRouter,
    instance_id: u64,
) -> std::collections::HashMap<u64, Tier> {
    use futures::StreamExt;
    // The raw discovery watcher awaits bootstrap, so bound dispatch AND stream drain.
    let fetch = async {
        let mut out = std::collections::HashMap::new();
        let req = Context::new(serde_json::Value::Null);
        match query.direct(req, instance_id).await {
            Ok(mut stream) => {
                while let Some(resp) = stream.next().await {
                    let data = resp.data.as_ref();
                    let tiers = data
                        .and_then(|v| v.get("tiers"))
                        .and_then(|t| t.as_object());
                    if let Some(hashes) = data
                        .and_then(|v| v.get("hashes"))
                        .and_then(|h| h.as_array())
                    {
                        for h in hashes {
                            if let Some(hash) = h.as_u64() {
                                let tier = tiers
                                    .and_then(|m| m.get(&hash.to_string()))
                                    .and_then(|v| v.as_str())
                                    .map(|s| {
                                        if s == "host" {
                                            Tier::Host
                                        } else {
                                            Tier::Device
                                        }
                                    })
                                    .unwrap_or(Tier::Device);
                                out.insert(hash, tier);
                            }
                        }
                    }
                }
            }
            Err(e) => {
                tracing::warn!(instance_id, error = %e, "PIC: resident-segments fetch failed")
            }
        }
        out
    };
    match tokio::time::timeout(PIC_RESIDENT_QUERY_TIMEOUT, fetch).await {
        Ok(out) => out,
        Err(_) => {
            tracing::warn!(instance_id, "PIC: resident-segments fetch timed out");
            std::collections::HashMap::new()
        }
    }
}

/// One-shot PIC residency bootstrap for a single prefill worker.
///
/// Seeds the directory with every resident `seg_token_hash` the worker reports
/// (as a `Store` for that instance). This closes the cold-start hit deficit that
/// pure event-sourcing leaves — the worker's pre-subscribe resident set never
/// emits a fresh `Store`, so without this seed those segments stay under-reported
/// until they are evicted+restored. Best-effort via [`pic_fetch_resident`].
async fn pic_bootstrap_instance(
    query: &ResidentQueryRouter,
    dir: &PicResidencyDirectory,
    instance_id: u64,
) {
    let resident = pic_fetch_resident(query, instance_id).await;
    let n = resident.len();
    for (hash, tier) in resident {
        // Bootstrap seeds from the worker's resident seg_token_hash set (which now
        // includes replicas, since replicas carry a real key post task-16). The
        // endpoint returns no replica-ness, so seed is_replica=false (tentative);
        // it DOES carry each hash's tier (resync ground truth), so seed that tier
        // (Device when absent). Live Store/Remove events carry truthful flags/tiers
        // thereafter.
        dir.apply(hash, instance_id, ResidencyOp::Store, false, tier);
    }
    tracing::info!(
        instance_id,
        seeded = n,
        "PIC bootstrap: seeded resident segments"
    );
}

fn subscribe_pic_raw_workers(
    client: &Client,
) -> (
    tokio::sync::watch::Receiver<Vec<Instance>>,
    std::collections::HashSet<u64>,
    Arc<std::sync::Mutex<std::collections::HashSet<u64>>>,
) {
    let mut rx = client.instance_source.as_ref().clone();
    let prev: std::collections::HashSet<_> =
        rx.borrow_and_update().iter().map(Instance::id).collect();
    let raw_workers = Arc::new(std::sync::Mutex::new(prev.clone()));
    (rx, prev, raw_workers)
}

fn apply_pic_raw_worker_snapshot(
    prev: &mut std::collections::HashSet<u64>,
    now: std::collections::HashSet<u64>,
    dir: &PicResidencyDirectory,
    route: &Arc<std::sync::Mutex<PicRouteState>>,
    raw_workers: &Arc<std::sync::Mutex<std::collections::HashSet<u64>>>,
    processed: &tokio::sync::watch::Sender<()>,
) -> Vec<u64> {
    let gone: Vec<_> = prev.difference(&now).copied().collect();
    let arrived: Vec<_> = now.difference(prev).copied().collect();
    // Scatter uses the same raw_workers -> PicRouteState order while assigning.
    // Updating the absolute raw snapshot under this lock makes raw removal and
    // ledger close atomic with respect to every new reservation.
    let mut raw_workers = raw_workers
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    for &worker in &gone {
        dir.purge_instance(worker);
    }
    if !gone.is_empty() {
        let mut route = route
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let generation = route.generation();
        for worker in gone {
            route.close_worker(generation, worker);
        }
    }
    *prev = now;
    raw_workers.clone_from(prev);
    // Publish only after removals/closures and the reservable snapshot are applied.
    processed.send_replace(());
    arrived
}

pub(crate) async fn build_pic_scatter_router(
    client: &Client,
    prefill_chooser: &Arc<PrefillRouter>,
    router_mode: &str,
    cancellation: tokio_util::sync::CancellationToken,
) -> anyhow::Result<Arc<ScatterRouter>> {
    let policy = pic_policy_for_mode(router_mode)?;
    // Live segment-residency directory, fed from the `pic-residency`
    // event plane: prefill workers publish store/evict deltas which we
    // forward into `spawn_ingest`.
    let dir = Arc::new(PicResidencyDirectory::new_with_prune_config(
        prefill_chooser.pic_prune_config(),
    ));
    let directory_mode = dir.mode();
    let optimistic_ttl_ms = dir
        .optimistic_ttl()
        .and_then(|ttl| u64::try_from(ttl.as_millis()).ok())
        .unwrap_or(0);
    tracing::info!(
        mode = %directory_mode,
        optimistic_ttl_ms,
        router_max_tree_size = prefill_chooser.pic_prune_config().max_tree_size,
        router_prune_target_ratio = prefill_chooser.pic_prune_config().prune_target_ratio,
        "PIC scatter: resolved directory configuration"
    );
    // Subject scoping: the residency HOLDERS are the prefill workers (the
    // scatter fan-out targets `{ns}.prefill.generate`, and the combine home
    // is itself a prefill worker). Each worker publishes its store/evict
    // deltas on ITS OWN component's `pic-residency` subject
    // (`EventPublisher(self.generate_endpoint, "pic-residency")` in the sglang handler),
    // i.e. on the `prefill` component — NOT on this frontend's public
    // (decode/backend) component. So we subscribe on the `prefill`
    // component of the SAME namespace, else no events arrive.
    // ponytail: component name "prefill" is the fixed disagg convention
    // (`dyn://{ns}.prefill.generate`, sglang args.py); make it an env knob
    // if a deployment ever renames the prefill component.
    let component = client
        .endpoint
        .component()
        .namespace()
        .component("prefill")?;
    let component_name = component.name().to_string();
    let namespace_name = component.namespace().name();
    let gen_client = component.endpoint("generate").client().await?;
    let (mut raw_rx, mut raw_prev, raw_workers) = subscribe_pic_raw_workers(&gen_client);
    let (raw_processed_tx, raw_processed_rx) = tokio::sync::watch::channel(());
    if directory_mode.accepts_events() {
        tracing::info!(
            %namespace_name,
            %component_name,
            "PIC scatter: subscribing to pic-residency on prefill component"
        );
        let (tx, rx) = tokio::sync::mpsc::channel::<Vec<u8>>(1024);
        // Bridge native events into the residency ingest queue.
        let task_cancel = cancellation.child_token();
        tokio::spawn(async move {
            tokio::select! { _ = task_cancel.cancelled() => {}, _ = async move {
                let mut subscriber = match dynamo_runtime::transports::event_plane::EventSubscriber::for_component(
                        &component,
                        "pic-residency",
                    )
                    .await
                    {
                        Ok(s) => s,
                        Err(e) => {
                            tracing::error!(error = %e, "PIC scatter: failed to subscribe to pic-residency");
                            return;
                        }
                    };
                tracing::info!(
                    subject = "pic-residency",
                    "PIC scatter: subscribed to residency events"
                );
                while let Some(event) = subscriber.next().await {
                    match event {
                        Ok(envelope) => {
                            if tx.send(envelope.payload.to_vec()).await.is_err() {
                                break; // ingest task gone
                            }
                        }
                        Err(e) => {
                            tracing::warn!(error = %e, "PIC scatter: pic-residency event error")
                        }
                    }
                }
            } => {} }
        });
        // Directory ingest loop (applies pure Store/Remove deltas — no TTL).
        let checkpoint_chooser = prefill_chooser.clone();
        tokio::spawn(PicResidencyDirectory::spawn_ingest_with_checkpoint_stores(
            dir.clone(),
            rx,
            move |hash| {
                if let Some(controller) = checkpoint_chooser.pic_dynamic_cache() {
                    controller.remember_checkpoint(hash);
                }
            },
        ));
    }

    // One-shot bootstrap + worker-death cleanup. A SINGLE task drives
    // both off the prefill generate client's raw discovery watch (NOT a
    // periodic poll or fault-detection availability):
    //   - on first observation AND whenever a new instance appears, fetch
    //     that worker's resident seg_token_hash set ONCE and seed the
    //     directory (closes the pure-event cold-start hit deficit);
    //   - when an instance leaves, purge its entries (it emits no Remove).
    // One fetch per (re)connection — never periodic.
    let purge_dir = dir.clone();
    let purge_prefill = prefill_chooser.clone();
    let purge_raw_workers = raw_workers.clone();
    let task_cancel = cancellation.child_token();
    tokio::spawn(async move {
        tokio::select! { _ = task_cancel.cancelled() => {}, _ = async move {
            // Query router for the prefill component's `pic_resident_segments`
            // control-plane endpoint (reuses sglang get_internal_state(); no
            // data-plane touch). Fault detection off — best-effort query path.
            let query = if directory_mode.accepts_events() {
                pic_resident_query_router(&gen_client).await
            } else {
                None
            };
            if directory_mode.accepts_events() && query.is_none() {
                tracing::warn!("PIC bootstrap: query router unavailable; skipping seed");
            }

            let now = raw_rx
                .borrow_and_update()
                .iter()
                .map(Instance::id)
                .collect();
            apply_pic_raw_worker_snapshot(
                &mut raw_prev,
                now,
                &purge_dir,
                &purge_prefill.pic_route_state(),
                &purge_raw_workers,
                &raw_processed_tx,
            );
            // Seed all initially-live prefill workers once.
            if let Some(query) = query.as_ref() {
                for &id in &raw_prev {
                    pic_bootstrap_instance(query, &purge_dir, id).await;
                }
            }
            while raw_rx.changed().await.is_ok() {
                let now: std::collections::HashSet<u64> = raw_rx
                    .borrow_and_update()
                    .iter()
                    .map(Instance::id)
                    .collect();
                let arrived = apply_pic_raw_worker_snapshot(
                    &mut raw_prev,
                    now,
                    &purge_dir,
                    &purge_prefill.pic_route_state(),
                    &purge_raw_workers,
                    &raw_processed_tx,
                );
                for arrived in arrived {
                    if let Some(query) = query.as_ref() {
                        tracing::info!(
                            instance_id = arrived,
                            "PIC bootstrap: new prefill worker; seeding its residency"
                        );
                        pic_bootstrap_instance(query, &purge_dir, arrived).await;
                    }
                }
            }
        } => {} }
    });

    tracing::info!(?policy, "PIC scatter router enabled");
    Ok(ScatterRouter::new(
        dir,
        policy,
        prefill_chooser.clone(),
        raw_workers,
        raw_processed_rx,
        client.endpoint.component().drt().connection_id(),
    ))
}

#[cfg(test)]
mod pic_tests {
    use super::*;
    use std::collections::HashSet;

    use crate::scatter_router::pic_reservable_workers;

    use dynamo_runtime::{
        Runtime,
        component::{Instance, TransportType},
        distributed::DistributedConfig,
        pipeline::{
            AsyncEngine, AsyncEngineContextProvider, Error, ManyOut, ResponseStream, SingleIn,
            async_trait,
        },
    };

    struct ResidentEngine {
        hold_before_response: bool,
        release: tokio_util::sync::CancellationToken,
        entered: Arc<tokio::sync::Notify>,
    }

    #[async_trait]
    impl AsyncEngine<SingleIn<serde_json::Value>, ManyOut<Annotated<serde_json::Value>>, Error>
        for ResidentEngine
    {
        async fn generate(
            &self,
            request: SingleIn<serde_json::Value>,
        ) -> Result<ManyOut<Annotated<serde_json::Value>>, Error> {
            use futures::StreamExt;
            self.entered.notify_one();
            if self.hold_before_response {
                self.release.cancelled().await;
            }
            let release = self.release.clone();
            let response = Annotated::from_data(serde_json::json!({
                "hashes": [23, 24], "tiers": {"24": "host"},
            }));
            let stream = futures::stream::iter([response]).chain(
                futures::stream::once(async move {
                    release.cancelled().await;
                    None
                })
                .filter_map(futures::future::ready),
            );
            Ok(ResponseStream::new(Box::pin(stream), request.context()))
        }
    }

    #[tokio::test]
    async fn resident_fetch_bounds_dispatch_and_entire_stream() {
        use dynamo_runtime::pipeline::network::Ingress;
        use std::time::Duration;

        for hold_before_response in [true, false] {
            let runtime = Runtime::from_current().unwrap();
            let drt = DistributedRuntime::new(runtime, DistributedConfig::process_local())
                .await
                .unwrap();
            let endpoint = drt
                .namespace(format!("resident-timeout-{hold_before_response}"))
                .unwrap()
                .component("prefill")
                .unwrap()
                .endpoint("pic_resident_segments");
            let release = tokio_util::sync::CancellationToken::new();
            let entered = Arc::new(tokio::sync::Notify::new());
            let started = endpoint
                .clone()
                .endpoint_builder()
                .handler(
                    Ingress::for_engine(Arc::new(ResidentEngine {
                        hold_before_response,
                        release: release.clone(),
                        entered: entered.clone(),
                    }))
                    .unwrap(),
                )
                .graceful_shutdown(false)
                .start_with_registration()
                .await
                .unwrap();
            let client = endpoint.client().await.unwrap();
            let instance_id = client.wait_for_instances().await.unwrap()[0].id();
            let query = PushRouter::from_client_no_fault_detection(client, RouterMode::RoundRobin)
                .await
                .unwrap();

            let result = tokio::time::timeout(
                Duration::from_secs(5),
                pic_fetch_resident(&query, instance_id),
            )
            .await
            .expect("stalled residency query must not block raw discovery");
            tokio::time::timeout(Duration::from_secs(1), entered.notified())
                .await
                .expect("test worker must receive the query");
            assert!(
                result.is_empty(),
                "incomplete bootstrap must not seed partial residency"
            );

            release.cancel();
            let recovered = pic_fetch_resident(&query, instance_id).await;
            assert_eq!(
                recovered,
                std::collections::HashMap::from([(23, Tier::Device), (24, Tier::Host)]),
            );
            started.shutdown().await.unwrap();
        }
    }

    #[test]
    fn scatter_router_mode_to_policy() {
        use dynamo_llm::kv_router::extension::RoutingExtension;
        for (name, policy) in [
            ("pic_scatter_rr", PicPolicy::ScatterRr),
            ("pic_scatter_lpt", PicPolicy::ScatterLpt),
            ("pic_transfer_rr", PicPolicy::TransferRr),
            ("pic_transfer_lpt", PicPolicy::TransferLpt),
            ("pic_transfer_locality", PicPolicy::TransferLocality),
            ("pic_scatter_locality", PicPolicy::ScatterLocality),
            ("pic_dynamic_sched", PicPolicy::DynamicSched),
        ] {
            assert_eq!(pic_policy_for_mode(name).unwrap(), policy);
            assert!(crate::NebulaDynamo.validate(name, false).is_ok());
            assert!(crate::NebulaDynamo.validate(name, true).is_err());
        }
        assert!(crate::NebulaDynamo.validate("unknown", false).is_err());
    }

    #[test]
    fn raw_discovery_removed_closes_worker_but_availability_flap_does_not() {
        let dir = PicResidencyDirectory::new();
        dir.apply(0xAA, 7, ResidencyOp::Store, false, Tier::Device);
        let route = Arc::new(std::sync::Mutex::new(
            crate::scatter_router::PicRouteState::new(),
        ));
        let raw_workers = Arc::new(std::sync::Mutex::new(HashSet::from([7])));
        let (processed_tx, mut processed_rx) = tokio::sync::watch::channel(());
        assert!(!processed_rx.has_changed().unwrap());
        route.lock().unwrap().reserve(7, 11);
        let mut raw_prev = HashSet::from([7]);

        let availability_after_report_instance_down = HashSet::<u64>::new();
        assert!(availability_after_report_instance_down.is_empty());
        assert_eq!(route.lock().unwrap().load(7), 11);
        assert!(dir.holders(0xAA).contains(&7));

        let arrived = apply_pic_raw_worker_snapshot(
            &mut raw_prev,
            HashSet::new(),
            &dir,
            &route,
            &raw_workers,
            &processed_tx,
        );
        assert!(arrived.is_empty());
        assert!(raw_prev.is_empty());
        assert!(raw_workers.lock().unwrap().is_empty());
        assert!(processed_rx.has_changed().unwrap());
        assert_eq!(route.lock().unwrap().load(7), 0);
        assert!(!dir.holders(0xAA).contains(&7));

        processed_rx.borrow_and_update();
        let arrived = apply_pic_raw_worker_snapshot(
            &mut raw_prev,
            HashSet::from([8]),
            &dir,
            &route,
            &raw_workers,
            &processed_tx,
        );
        assert_eq!(arrived, [8]);
        assert!(processed_rx.has_changed().unwrap());
        assert_eq!(*raw_workers.lock().unwrap(), HashSet::from([8]));
    }

    #[tokio::test]
    async fn raw_receiver_is_subscribed_before_first_reservation() {
        let runtime = Runtime::from_current().unwrap();
        let drt = DistributedRuntime::new(runtime, DistributedConfig::process_local())
            .await
            .unwrap();
        let client = drt
            .namespace("raw-subscribe-test")
            .unwrap()
            .component("prefill")
            .unwrap()
            .endpoint("generate")
            .client()
            .await
            .unwrap();
        let (_raw_rx, raw_prev, raw_workers) = subscribe_pic_raw_workers(&client);
        assert!(raw_prev.is_empty());
        assert!(pic_reservable_workers(&[7], &raw_workers.lock().unwrap()).is_empty());

        raw_workers.lock().unwrap().insert(7);
        assert_eq!(
            pic_reservable_workers(&[7], &raw_workers.lock().unwrap()),
            vec![7]
        );

        let instance = Instance {
            component: "prefill".to_string(),
            endpoint: "generate".to_string(),
            namespace: "raw-subscribe-test".to_string(),
            instance_id: 7,
            transport: TransportType::Nats("ignored".to_string()),
            device_type: None,
            request_plane_codec: None,
        };
        let (tx, mut coalesced_rx) = tokio::sync::watch::channel(Vec::<Instance>::new());
        tx.send(vec![instance]).unwrap();
        tx.send(Vec::new()).unwrap();
        coalesced_rx.changed().await.unwrap();
        let coalesced_now = coalesced_rx
            .borrow_and_update()
            .iter()
            .map(Instance::id)
            .collect();
        let coalesced_workers = Arc::new(std::sync::Mutex::new(HashSet::new()));
        apply_pic_raw_worker_snapshot(
            &mut HashSet::new(),
            coalesced_now,
            &PicResidencyDirectory::new(),
            &Arc::new(std::sync::Mutex::new(PicRouteState::new())),
            &coalesced_workers,
            &tokio::sync::watch::channel(()).0,
        );
        assert!(
            pic_reservable_workers(&[7], &coalesced_workers.lock().unwrap()).is_empty(),
            "coalesced raw add-then-remove must never make worker 7 reservable"
        );
    }
}
