use std::sync::{Arc, Mutex};
use std::time::{SystemTime, UNIX_EPOCH};

use anyhow::{Context as _, Result};
use dynamo_kv_router::{config::KvRouterConfig, protocols::TokensWithHashes};
use dynamo_runtime::{
    component::Client,
    pipeline::{Context, PushRouter, RouterMode},
    protocols::annotated::Annotated,
};
use futures::StreamExt;
use nebula_core::dynamic_cache_policy::{DynamicCachePolicy, cache_shares};
use tokio::sync::watch;

use super::{PIC_WORK_CLOSE_ATTEMPT_TIMEOUT, pic_scatter_handle_leaf};
use dynamo_llm::protocols::common::llm_backend::PreprocessedRequest;
use nebula_core::directory::PicResidencyDirectory;

#[derive(Clone)]
pub(crate) struct DynamicCacheController {
    is_eagle: bool,
    policy: Arc<Mutex<DynamicCachePolicy>>,
    updates: watch::Sender<(u64, f64)>,
}

pub(super) use nebula_core::feedback::{CacheFeedback, checkpoint_prefixes, known_history};

impl DynamicCacheController {
    pub(crate) async fn new(
        generate_client: &Client,
        cancellation: tokio_util::sync::CancellationToken,
        model: &str,
        namespace: &str,
        block_size: u32,
        is_eagle: bool,
        config: KvRouterConfig,
    ) -> Result<Self> {
        let endpoint = &generate_client.endpoint;
        anyhow::ensure!(
            block_size > 0,
            "dynamic-cache requires a nonzero KV block size"
        );
        let update_requests = std::env::var("PIC_DYNAMIC_CACHE_UPDATE_REQUESTS")
            .unwrap_or_else(|_| "16".to_owned())
            .parse::<std::num::NonZeroUsize>()
            .context("PIC_DYNAMIC_CACHE_UPDATE_REQUESTS must be a positive integer")?
            .get();
        let (fixed_p, initial_p) = cache_shares(
            std::env::var("PIC_DYNAMIC_CACHE_FIXED_P").ok().as_deref(),
            std::env::var("PIC_DYNAMIC_CACHE_INITIAL_P").ok().as_deref(),
        )
        .map_err(anyhow::Error::msg)?;
        config.validate().map_err(anyhow::Error::msg)?;
        let control_endpoint = endpoint
            .component()
            .namespace()
            .component("backend")?
            .endpoint(pic_scatter_handle_leaf(namespace));
        let control = PushRouter::<serde_json::Value, Annotated<serde_json::Value>>::from_client_no_fault_detection(
            control_endpoint.client().await?, RouterMode::RoundRobin,
        ).await?;
        let (updates, mut receiver) = watch::channel((version(), initial_p));
        tracing::info!(
            p = initial_p,
            update_requests,
            fixed = fixed_p.is_some(),
            "dynamic-cache partition initialized"
        );
        let mut workers = (*generate_client.instance_source).clone();
        let cancel = cancellation;
        let (model, namespace) = (model.to_owned(), namespace.to_owned());
        tokio::spawn(async move {
            let mut retry = true;
            loop {
                tokio::select! {
                    _ = cancel.cancelled() => return,
                    result = receiver.changed() => if result.is_err() { return; },
                    result = workers.changed() => if result.is_err() { return; },
                    _ = tokio::time::sleep(std::time::Duration::from_secs(5)), if retry => {},
                }
                let (version, p) = *receiver.borrow_and_update();
                let ids: Vec<_> = workers.borrow_and_update().iter().map(|w| w.id()).collect();
                let payload = serde_json::json!({
                    "op": "cache_partition", "model": model, "namespace": namespace,
                    "version": version, "p": p,
                });
                let results = futures::future::join_all(ids.into_iter().map(|worker| {
                    let control = &control;
                    let payload = payload.clone();
                    async move {
                        let attempt = async {
                            let mut stream = control.direct(Context::new(payload), worker).await?;
                            let reply = stream.next().await;
                            Ok::<_, anyhow::Error>(reply.is_some_and(|r| {
                                !r.is_error()
                                    && r.data.as_ref().is_some_and(|d| d["success"] == true)
                            }))
                        };
                        matches!(
                            tokio::time::timeout(PIC_WORK_CLOSE_ATTEMPT_TIMEOUT, attempt).await,
                            Ok(Ok(true))
                        )
                    }
                }))
                .await;
                retry = results.iter().any(|success| !success);
                tracing::info!(
                    version,
                    p,
                    workers = results.len(),
                    acknowledged = results.iter().filter(|success| **success).count(),
                    "dynamic-cache partition broadcast"
                );
                if retry {
                    tracing::warn!(
                        "dynamic-cache partition broadcast incomplete; retrying latest share"
                    );
                }
            }
        });
        Ok(Self {
            is_eagle,
            policy: Arc::new(Mutex::new(DynamicCachePolicy::new(
                config.router_max_tree_size,
                update_requests,
                fixed_p,
                initial_p,
            ))),
            updates,
        })
    }

    pub(super) fn feedback(
        &self,
        req: &PreprocessedRequest,
        prefix_segments: &[(usize, usize)],
        prefix_cacheable: &[bool],
        prefix_roles: Option<&[String]>,
        segments: &[(usize, usize)],
        hashes: &[u64],
        workers: &[u64],
        directory: &PicResidencyDirectory,
        home: u64,
    ) -> CacheFeedback {
        let (token_ids, mm_infos) = req.block_mm_routing_info();
        // Segment boundaries, not allocator pages, identify usable checkpoints.
        let mut tokens = TokensWithHashes::new(token_ids.to_vec(), 1).with_is_eagle(self.is_eagle);
        if let Some(name) = req.routing.as_ref().and_then(|r| r.lora_name.clone()) {
            tokens = tokens.with_lora_name(name);
        }
        if let Some(infos) = mm_infos {
            tokens = tokens.with_mm_infos(infos.to_vec());
        }
        let prefixes = checkpoint_prefixes(
            tokens.get_or_compute_seq_hashes(), prefix_segments, prefix_cacheable, prefix_roles, home,
        );
        let (known_prefixes, known_pic) = {
            let policy = self.policy.lock().unwrap();
            known_history(&policy, &prefixes, hashes)
        };
        CacheFeedback {
            prefixes,
            known_prefixes,
            known_pic,
            segments: segments.to_vec(),
            hashes: hashes.to_vec(),
            // Capture before this request advertises its own optimistic placement.
            resident: hashes
                .iter()
                .map(|&hash| directory.holders(hash).iter().any(|w| workers.contains(w)))
                .collect(),
            remember_pic: directory.mode().accepts_optimistic(),
            pc_end: 0,
        }
    }

    pub(crate) fn remember_checkpoint(&self, hash: u64) {
        // Insertion is not a hit, loss, request sample or partition update.
        self.policy.lock().unwrap().remember_prefix(&[hash]);
    }

    pub(super) fn apply_feedback(&self, feedback: CacheFeedback) -> bool {
        if !feedback.valid() {
            tracing::warn!("invalid dynamic-cache checkpoint feedback; skipping sample");
            return false;
        }
        let mut policy = self.policy.lock().unwrap();
        if let Some(p) = feedback.observe_validated(&mut policy) {
            self.updates.send_if_modified(|value| {
                if value.1 == p {
                    return false;
                }
                *value = (version().max(value.0 + 1), p);
                true
            });
        }
        if feedback.remember_pic {
            policy.remember_pic(&feedback.hashes);
        }
        true
    }

    #[cfg(test)]
    pub(super) fn test_controller() -> (Arc<Self>, watch::Receiver<(u64, f64)>) {
        let (updates, receiver) = watch::channel((0, 0.5));
        (
            Arc::new(Self {
                is_eagle: false,
                policy: Mutex::new(DynamicCachePolicy::new(16, 1, None, 0.5)).into(),
                updates,
            }),
            receiver,
        )
    }
}

fn version() -> u64 {
    // ponytail: one controller per model, with a wall-clock epoch across restarts.
    // Multiple writers would need a leader/epoch protocol instead.
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .expect("clock before epoch")
        .as_nanos() as u64
}

#[cfg(test)]
mod tests {
    use super::{CacheFeedback, DynamicCacheController, KvRouterConfig, checkpoint_prefixes};

    #[test]
    fn pic_pruning_config_preserves_defaults_and_custom_wire_values() {
        let default: KvRouterConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(default.router_max_tree_size, 1_048_576);
        assert_eq!(default.router_prune_target_ratio, 0.8);
        let wire = serde_json::to_value(&default).unwrap();
        assert!(wire.get("router_max_tree_size").is_none());
        assert!(wire.get("router_prune_target_ratio").is_none());
        let custom: KvRouterConfig = serde_json::from_value(serde_json::json!({
            "router_max_tree_size": 10,
            "router_prune_target_ratio": 0.5
        }))
        .unwrap();
        let decoded: KvRouterConfig =
            serde_json::from_value(serde_json::to_value(custom).unwrap()).unwrap();
        assert_eq!(decoded.router_max_tree_size, 10);
        assert_eq!(decoded.router_prune_target_ratio, 0.5);
        for invalid in [
            serde_json::json!({"router_max_tree_size": 0}),
            serde_json::json!({"router_prune_target_ratio": -0.1}),
            serde_json::json!({"router_prune_target_ratio": 1.1}),
        ] {
            assert!(serde_json::from_value::<KvRouterConfig>(invalid).is_err());
        }
    }

    #[test]
    fn checkpoint_identity_is_local_to_home_and_complete_segment_boundary() {
        let a = checkpoint_prefixes(&[11, 12, 13, 14], &[(0, 2), (2, 4)], &[true, false], None, 1);
        let b = checkpoint_prefixes(&[11, 12, 13, 14], &[(0, 2), (2, 4)], &[true, false], None, 2);
        assert_eq!(a.iter().map(|x| x.1).collect::<Vec<_>>(), vec![2, 4]);
        assert_ne!(a[0].0, b[0].0);
        assert_eq!(
            a,
            checkpoint_prefixes(&[11, 12, 13, 14], &[(0, 2), (2, 4)], &[true, false], None, 1)
        );
    }

    #[test]
    fn stored_checkpoint_can_generate_ghost_before_its_first_hit() {
        let (controller, updates) = DynamicCacheController::test_controller();
        controller.remember_checkpoint(11);
        assert_eq!(controller.policy.lock().unwrap().p, 0.5);
        assert!(!updates.has_changed().unwrap());
        assert!(controller.apply_feedback(CacheFeedback {
            prefixes: vec![(11, 2)],
            known_prefixes: vec![11],
            known_pic: vec![],
            segments: vec![(0, 2)],
            hashes: vec![21],
            resident: vec![false],
            remember_pic: false,
            pc_end: 0,
        }));
        assert!(controller.policy.lock().unwrap().p > 0.5);
        assert!(updates.has_changed().unwrap());
    }

    #[test]
    fn full_prompt_checkpoint_includes_query_without_caching_query_as_pic() {
        let prefixes = checkpoint_prefixes(&[11, 12, 13, 14], &[(0, 2)], &[true], None, 1);
        assert_eq!(prefixes.iter().map(|x| x.1).collect::<Vec<_>>(), vec![2, 4]);
        assert!(
            CacheFeedback {
                prefixes,
                known_prefixes: vec![],
                known_pic: vec![],
                segments: vec![(0, 2)],
                hashes: vec![21],
                resident: vec![false],
                remember_pic: false,
                pc_end: 4,
            }
            .valid()
        );
    }

    #[test]
    fn only_valid_worker_checkpoint_feedback_updates_policy() {
        let (controller, mut updates) = DynamicCacheController::test_controller();
        let mut feedback = CacheFeedback {
            prefixes: vec![(11, 2)],
            known_prefixes: vec![11],
            known_pic: vec![],
            segments: vec![(0, 2)],
            hashes: vec![21],
            resident: vec![false],
            remember_pic: false,
            pc_end: 3,
        };
        assert!(!controller.apply_feedback(feedback.clone()));
        assert!(!updates.has_changed().unwrap());
        feedback.pc_end = 2;
        assert!(controller.apply_feedback(feedback.clone()));
        assert!(!updates.has_changed().unwrap());
        updates.borrow_and_update();
        feedback.pc_end = 0;
        controller.apply_feedback(feedback.clone());
        assert!(updates.borrow_and_update().1 > 0.5);
        controller.apply_feedback(feedback);
        assert!(!updates.has_changed().unwrap());
    }

    #[test]
    fn malformed_echoed_layout_supplies_no_ghost_evidence() {
        let base = CacheFeedback {
            prefixes: vec![(1, 2), (2, 4)],
            known_prefixes: vec![],
            known_pic: vec![],
            segments: vec![(0, 2), (2, 4)],
            hashes: vec![3, 4],
            resident: vec![false, false],
            remember_pic: false,
            pc_end: 0,
        };
        assert!(base.valid());
        let mut invalid = base.clone();
        invalid.resident.pop();
        assert!(!invalid.valid());
        let mut invalid = base.clone();
        invalid.prefixes.swap(0, 1);
        assert!(!invalid.valid());
        let mut invalid = base;
        invalid.segments[1].0 = 1;
        assert!(!invalid.valid());
    }

    #[test]
    fn current_request_store_before_completion_is_not_a_ghost_revisit() {
        let (controller, updates) = DynamicCacheController::test_controller();
        let mut feedback = CacheFeedback {
            prefixes: vec![(11, 2)],
            known_prefixes: vec![],
            known_pic: vec![],
            segments: vec![(0, 2)],
            hashes: vec![21],
            resident: vec![true],
            remember_pic: false,
            pc_end: 0,
        };
        assert!(!controller.policy.lock().unwrap().knows_checkpoint(11));
        // Residency publication can overtake this request's completion RPC.
        controller.remember_checkpoint(11);
        assert!(controller.apply_feedback(feedback.clone()));
        assert_eq!(controller.policy.lock().unwrap().p, 0.5);
        assert!(!updates.has_changed().unwrap());
        assert!(controller.policy.lock().unwrap().knows_checkpoint(11));

        // A subsequent request really knew the earlier store before dispatch.
        feedback.known_prefixes.push(11);
        assert!(controller.apply_feedback(feedback));
        assert!(controller.policy.lock().unwrap().p > 0.5);
        assert!(updates.has_changed().unwrap());
    }

    #[test]
    fn overlapping_cold_pic_requests_do_not_create_ghost_revisits() {
        let (controller, updates) = DynamicCacheController::test_controller();
        // Both requests captured this cold-miss snapshot before either completed.
        let first = CacheFeedback {
            prefixes: vec![],
            known_prefixes: vec![],
            known_pic: vec![],
            segments: vec![(0, 2)],
            hashes: vec![21],
            resident: vec![false],
            remember_pic: true,
            pc_end: 0,
        };
        let mut revisit = first.clone();
        let second = first.clone();
        assert!(controller.apply_feedback(first));
        assert!(controller.apply_feedback(second));
        assert_eq!(controller.policy.lock().unwrap().p, 0.5);
        assert!(!updates.has_changed().unwrap());
        // A later request that knew the earlier store still supplies a real miss.
        revisit.known_pic.push(21);
        assert!(controller.apply_feedback(revisit));
        assert!(controller.policy.lock().unwrap().p < 0.5);
        assert!(updates.has_changed().unwrap());
    }
}
