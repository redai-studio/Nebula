//! Prefill lifecycle integration for the Nebula routing plugin.

use std::sync::{Arc, Mutex};

use anyhow::Result;
use dynamo_kv_router::config::KvRouterConfig;
use dynamo_runtime::component::Client;
use nebula_core::directory::PicPruneConfig;

use super::{dynamic_cache::DynamicCacheController, policy::PicRouteState};

pub(crate) struct PicPrefillPlugin {
    pub(crate) route_state: Arc<Mutex<PicRouteState>>,
    pub(crate) prune_config: PicPruneConfig,
}

impl PicPrefillPlugin {
    pub(crate) fn new(config: Option<&KvRouterConfig>) -> Self {
        Self {
            route_state: Arc::new(Mutex::new(PicRouteState::new())),
            prune_config: config.map_or_else(Default::default, |config| PicPruneConfig {
                ttl: std::time::Duration::from_secs_f64(config.router_ttl_secs),
                max_tree_size: config.router_max_tree_size,
                prune_target_ratio: config.router_prune_target_ratio,
            }),
        }
    }
}

#[dynamo_runtime::pipeline::async_trait]
impl dynamo_llm::kv_router::extension::PrefillState for PicPrefillPlugin {
    async fn activate(
        &self,
        client: &Client,
        cancellation: tokio_util::sync::CancellationToken,
        model: &str,
        namespace: &str,
        block_size: u32,
        is_eagle: bool,
        config: Option<KvRouterConfig>,
    ) -> Result<Option<dynamo_llm::kv_router::extension::BindingState>> {
        if std::env::var("PIC_EVICT_POLICY").unwrap_or_else(|_| "dynamic-cache".into()) == "dynamic-cache" {
            let controller = DynamicCacheController::new(
                client,
                cancellation,
                model,
                namespace,
                block_size,
                is_eagle,
                config.unwrap_or_default(),
            )
            .await?;
            return Ok(Some(Arc::new(controller)));
        }
        Ok(None)
    }
}

/// Typed access is kept in Nebula; Dynamo stores opaque per-router/binding state.
pub(crate) trait PrefillStateExt:
    dynamo_llm::kv_router::prefill_router::PrefillRouterLifecycle
{
    fn pic_state(&self) -> Arc<PicPrefillPlugin> {
        let state: Arc<dyn std::any::Any + Send + Sync> = self
            .extension_state()
            .expect("Nebula routing extension registered before construction");
        state
            .downcast::<PicPrefillPlugin>()
            .ok()
            .expect("Nebula prefill state")
    }
    fn pic_route_state(&self) -> Arc<Mutex<PicRouteState>> {
        self.pic_state().route_state.clone()
    }
    fn pic_prune_config(&self) -> PicPruneConfig {
        self.pic_state().prune_config.clone()
    }
    fn pic_dynamic_cache(&self) -> Option<Arc<DynamicCacheController>> {
        self.binding_state()
            .and_then(|state| state.downcast::<DynamicCacheController>().ok())
    }
}
impl<T: dynamo_llm::kv_router::prefill_router::PrefillRouterLifecycle + ?Sized> PrefillStateExt
    for T
{
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn native_wire_defaults_match_nebula_retention() {
        let native = PicPrefillPlugin::new(Some(&KvRouterConfig::default())).prune_config;
        let nebula = PicPruneConfig::default();
        assert_eq!(native.ttl, nebula.ttl);
        assert_eq!(native.max_tree_size, nebula.max_tree_size);
        assert_eq!(native.prune_target_ratio, nebula.prune_target_ratio);
    }
}
