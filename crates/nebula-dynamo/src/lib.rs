//! Nebula's Dynamo adapter; native crates depend only on the extension contract.
use anyhow::{Context as _, Result};
use dynamo_kv_router::config::KvRouterConfig;
use dynamo_llm::{
    discovery::ModelManager,
    kv_router::{
        PrefillRouter,
        extension::{self, PrefillState, RoutingExtension, RoutingOperator},
    },
    preprocessor::extension::TokenizedText,
    tokenizers::traits::Tokenizer,
};
use dynamo_runtime::{
    DistributedRuntime,
    component::Client,
    pipeline::{ManyOut, SingleIn, async_trait, network::Ingress},
    protocols::annotated::Annotated,
    utils::task::CriticalTaskExecutionHandle,
};
use scatter_router::{PicLoadAck, PicLoadEngine, PicPrefillPlugin, pic_scatter_handle_leaf};
use std::sync::{Arc, Once};
use tokio_util::sync::CancellationToken;

mod routing;
pub mod scatter_router;
mod tokenization;

/// Called by the linked Python extension before any frontend or worker is built.
pub fn register() {
    static REGISTER: Once = Once::new();
    REGISTER.call_once(|| {
        assert!(
            extension::install_routing_extension(Arc::new(NebulaDynamo)),
            "a routing extension is already installed"
        );
    });
}

struct NebulaDynamo;
#[async_trait]
impl RoutingExtension for NebulaDynamo {
    fn tokenize_text(
        &self,
        tokenizer: &Arc<dyn Tokenizer>,
        prompt: &str,
    ) -> Option<futures::future::BoxFuture<'static, Result<TokenizedText>>> {
        tokenization::tokenize_text(tokenizer, prompt)
    }
    fn validate(&self, name: &str, lora_enabled: bool) -> Result<()> {
        routing::pic_policy_for_mode(name)?;
        anyhow::ensure!(
            !lora_enabled,
            "Nebula PIC routing does not support LoRA serving"
        );
        Ok(())
    }
    fn prefill_state(&self, config: Option<&KvRouterConfig>) -> Arc<dyn PrefillState> {
        Arc::new(PicPrefillPlugin::new(config))
    }
    async fn routing(
        &self,
        client: &Client,
        prefill: &Arc<PrefillRouter>,
        mode: &str,
        cancellation: CancellationToken,
    ) -> Result<Arc<RoutingOperator>> {
        Ok(routing::build_pic_scatter_router(client, prefill, mode, cancellation).await?)
    }
    fn ensure_namespace(
        &self,
        runtime: &DistributedRuntime,
        manager: Arc<ModelManager>,
        namespace: &str,
    ) -> Result<()> {
        let component = runtime.namespace(namespace)?.component("backend")?;
        let endpoint = component.endpoint(&pic_scatter_handle_leaf(namespace));
        let engine = Arc::new(PicLoadEngine::new(
            manager,
            runtime.connection_id(),
            namespace.to_string(),
        ));
        let ingress =
            Ingress::<SingleIn<serde_json::Value>, ManyOut<Annotated<PicLoadAck>>>::for_engine(
                engine,
            )?;
        let description = format!("PIC load endpoint for namespace {namespace}");
        let handle = CriticalTaskExecutionHandle::new(
            move |_cancel_token| async move {
                endpoint
                    .endpoint_builder()
                    .handler(ingress)
                    .graceful_shutdown(true)
                    .start()
                    .await
                    .context("PIC load endpoint stopped")
            },
            runtime.primary_token(),
            &description,
        )?;
        handle.detach();
        Ok(())
    }
}
