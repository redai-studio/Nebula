//! PIC text encoding with the frontend's actual tokenizer.
use std::sync::Arc;

use anyhow::Result;
use dynamo_llm::{preprocessor::extension::TokenizedText, tokenizers::traits::Tokenizer};
use futures::future::BoxFuture;
use nebula_core::segments::{PIC_OPEN, PIC_CLOSE, assemble_segments, prompt_segments};

pub(crate) fn tokenize_text(
    tokenizer: &Arc<dyn Tokenizer>,
    prompt: &str,
) -> Option<BoxFuture<'static, Result<TokenizedText>>> {
    if !prompt.contains(PIC_OPEN) && !prompt.contains(PIC_CLOSE) {
        return None;
    }
    let tokenizer = tokenizer.clone();
    let prompt = prompt.to_owned();
    Some(Box::pin(async move {
        let parts = prompt_segments(&prompt).map_err(anyhow::Error::msg)?;
        // Dynamo's L1 tokenizer processes a batch serially. Split long prompts
        // at segment boundaries and join in input order on the existing pool.
        let groups = prompt.len().div_ceil(16 * 1024).clamp(1, 4);
        let width = parts.len().div_ceil(groups).max(1);
        let mut tasks = Vec::new();
        for group in parts.chunks(width) {
            let tokenizer = tokenizer.clone();
            let texts: Vec<_> = group.iter().map(|(s, _)| s.to_string()).collect();
            tasks.push(tokio::task::spawn_blocking(move || {
                let inputs: Vec<_> = texts.iter().map(String::as_str).collect();
                tokenizer.encode_batch(&inputs)
            }));
        }
        let mut encodings = Vec::with_capacity(parts.len());
        for task in tasks {
            encodings.extend(task.await??);
        }
        let (token_ids, metadata) = assemble_segments(
            encodings.iter().zip(parts).map(|(e, (_, local))| (e.token_ids(), local)),
        );
        let serde_json::Value::Object(extra_args) = metadata else {
            unreachable!("segment metadata is an object")
        };
        Ok(TokenizedText {
            token_ids,
            extra_args,
        })
    }))
}

#[cfg(test)]
mod tests {
    use super::*;
    use dynamo_llm::{
        model_card::ModelDeploymentCard,
        preprocessor::OpenAIPreprocessor,
        protocols::{
            common::llm_backend::{BackendOutput, PreprocessedRequest},
            openai::completions::NvCreateCompletionRequest,
        },
    };
    use dynamo_runtime::{
        engine::{AsyncEngine, AsyncEngineContextProvider, ResponseStream},
        pipeline::{Context as PipelineContext, Error, ManyOut, Operator, SingleIn, async_trait},
        protocols::annotated::Annotated,
    };
    use futures::stream;
    use nebula_core::segments::pic_seg_token_hash;
    use std::sync::Mutex;
    #[derive(Default)]
    struct RecordingCompletionBackend(Mutex<Option<PreprocessedRequest>>);

    #[async_trait]
    impl AsyncEngine<SingleIn<PreprocessedRequest>, ManyOut<Annotated<BackendOutput>>, Error>
        for RecordingCompletionBackend
    {
        async fn generate(
            &self,
            request: SingleIn<PreprocessedRequest>,
        ) -> Result<ManyOut<Annotated<BackendOutput>>, Error> {
            let (request, context) = request.transfer(());
            *self.0.lock().unwrap() = Some(request);
            Ok(ResponseStream::new(
                Box::pin(stream::empty()),
                context.context(),
            ))
        }
    }

    #[tokio::test]
    async fn completion_operator_forwards_pic_segments_and_preserves_backend_args() {
        crate::register();
        let fixture = std::path::PathBuf::from(
            std::env::var("DYNAMO_CHECKOUT").expect("set DYNAMO_CHECKOUT to the matching fork"),
        )
        .join("lib/llm/tests/data/sample-models/mock-llama-3.1-8b-instruct");
        let mdc = ModelDeploymentCard::load_from_disk(fixture, None).unwrap();
        let preprocessor = OpenAIPreprocessor::new(mdc).unwrap();

        let long = format!("<pic>{}</pic><|eot_id|>", "<|start_header_id|>".repeat(300)).repeat(7);
        for (prompt, token_data, flags) in [
            (long.as_str(), None, Some([true, false].repeat(7))),
            ("<|begin_of_text|><pic><|start_header_id|></pic><|eot_id|>", None, Some(vec![false, true, false])),
            ("<|begin_of_text|><|end_of_text|>", None, None),
            ("<pic><|begin_of_text|></pic><pic></pic>", None, Some(vec![true])),
            ("<pic><|begin_of_text|></pic><|end_of_text|>", Some(vec![1_u32, 2]), None),
        ] {
            let segment_tokens: Vec<Vec<u32>> = prompt_segments(prompt).unwrap().iter()
                .map(|(segment, _)| preprocessor.tokenize(segment).unwrap().token_ids().to_vec())
                .collect();
            assert!(segment_tokens.iter().all(|tokens| !tokens.is_empty()));
            let expected_tokens: Vec<u32> = token_data
                .clone()
                .unwrap_or_else(|| segment_tokens.iter().flatten().copied().collect());
            let request: NvCreateCompletionRequest = serde_json::from_value(serde_json::json!({
                "model": "test-model",
                "prompt": prompt,
                "max_tokens": 1,
                "detokenize": false,
                "nvext": {"extra_fields": ["engine_data"], "token_data": token_data}
            }))
            .unwrap();
            let backend = Arc::new(RecordingCompletionBackend::default());
            let next: Arc<
                dyn AsyncEngine<
                        SingleIn<PreprocessedRequest>,
                        ManyOut<Annotated<BackendOutput>>,
                        Error,
                    >,
            > = backend.clone();
            let _response =
                Operator::generate(preprocessor.as_ref(), PipelineContext::new(request), next)
                    .await
                    .unwrap();
            let forwarded = backend.0.lock().unwrap().take().unwrap();
            assert_eq!(forwarded.token_ids.as_ref(), &expected_tokens, "{prompt}");
            let extra = forwarded.extra_args.unwrap();
            assert_eq!(
                extra["nvext"]["extra_fields"],
                serde_json::json!(["engine_data"])
            );
            assert_eq!(extra["sampling_options"]["detokenize"], false);
            if let Some(cacheable) = flags {
                let mut offset = 0;
                let ranges: Vec<_> = segment_tokens
                    .iter()
                    .map(|tokens| {
                        let start = offset;
                        offset += tokens.len();
                        [start, offset]
                    })
                    .collect();
                assert_eq!(extra["pic_segments"], serde_json::json!(ranges));
                assert_eq!(extra["pic_segment_cacheable"], serde_json::json!(cacheable));
                assert_eq!(
                    extra["seg_token_hashes"],
                    serde_json::json!(
                        segment_tokens
                            .iter()
                            .map(|tokens| pic_seg_token_hash(tokens))
                            .collect::<Vec<_>>()
                    )
                );
            } else if token_data.is_some() {
                assert_eq!(extra["nvext"]["token_in"], true);
                assert!(extra.get("pic_segments").is_none());
                assert!(extra.get("seg_token_hashes").is_none());
            } else {
                assert_eq!(
                    extra,
                    serde_json::json!({
                        "nvext": {"extra_fields": ["engine_data"]},
                        "sampling_options": {"detokenize": false}
                    })
                );
            }
        }
    }
}
