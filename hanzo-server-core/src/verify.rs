//! `POST /v1/models/verify`: runs a bundled suite and returns the engine's receipt.

use axum::{extract::Json, extract::State, http::StatusCode, response::IntoResponse, Extension};
use hanzo_engine::receipt::{
    self, cached_weights_sha256, file_sha256, find_suite, EngineInfo, Generation, ModelInfo,
};
use hanzo_engine::{Hanzo, GIT_REVISION};
use serde::Deserialize;
use serde_json::json;
use utoipa::ToSchema;

use crate::{
    chat_completion::{parse_request, process_non_streaming_response, ChatCompletionResponder},
    defaults::Defaults,
    error::ApiError,
    handler_core::{create_response_channel, send_request_with_model},
    openai::ChatCompletionRequest,
    types::{ExtractedState, SharedState},
};

#[derive(Debug, Deserialize, ToSchema)]
#[serde(deny_unknown_fields)]
pub struct VerifyRequest {
    #[schema(example = "zen7")]
    pub model: String,
    #[schema(example = "quick-perf")]
    pub suite: String,
    pub max_tokens: Option<usize>,
    #[serde(default)]
    pub include_outputs: bool,
}

async fn generate(
    state: SharedState,
    defaults: &Defaults,
    model: &str,
    prompt: &str,
    max_tokens: usize,
) -> anyhow::Result<Generation> {
    let request: ChatCompletionRequest = serde_json::from_value(json!({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "max_tokens": max_tokens,
        "stream": false,
    }))?;
    let (tx, mut rx) = create_response_channel(None);
    let model_id = (model != "default").then(|| model.to_string());
    let (request, _) =
        parse_request(request, state.clone(), defaults, tx, None, None, None).await?;
    send_request_with_model(&state, request, model_id.as_deref()).await?;
    match process_non_streaming_response(&mut rx, state).await {
        ChatCompletionResponder::Json(r) => {
            let text = r
                .choices
                .first()
                .and_then(|c| c.message.content.clone())
                .unwrap_or_default();
            Ok(Generation {
                text,
                usage: r.usage,
            })
        }
        ChatCompletionResponder::ModelError(msg, _) => anyhow::bail!("model error: {msg}"),
        ChatCompletionResponder::InternalError(e) | ChatCompletionResponder::ValidationError(e) => {
            anyhow::bail!("{e}")
        }
        ChatCompletionResponder::Sse(_) => anyhow::bail!("unexpected stream"),
    }
}

#[utoipa::path(
  post,
  tag = "Hanzo",
  path = "/v1/models/verify",
  request_body = VerifyRequest,
  responses(
    (status = 200, description = "Verification receipt (hanzo.verification-receipt/1)"),
    (status = 404, description = "Model not found"),
    (status = 422, description = "Unknown suite or a suite with no bundled items"),
    (status = 500, description = "An item failed; no receipt is produced")
  )
)]
pub async fn verify_model(
    State(state): ExtractedState,
    Extension(defaults): Extension<Defaults>,
    Json(request): Json<VerifyRequest>,
) -> axum::response::Response {
    let suite = match find_suite(&request.suite) {
        Ok(s) => s,
        Err(e) => {
            return ApiError::new(StatusCode::UNPROCESSABLE_ENTITY, e.to_string()).into_response()
        }
    };
    let config = match state.config(Some(&request.model)) {
        Ok(c) => c,
        Err(e) => return ApiError::new(StatusCode::NOT_FOUND, e).into_response(),
    };
    let max_tokens = request.max_tokens.unwrap_or(suite.default_max_tokens);

    let artifacts = config.artifacts.clone().unwrap_or_default();
    let tokenizer = artifacts.tokenizer.clone();
    let hashed = tokio::task::spawn_blocking(move || {
        let weights = cached_weights_sha256(&artifacts.weights)?;
        let tokenizer = match tokenizer {
            Some(path) => file_sha256(&path)?,
            None => None,
        };
        anyhow::Ok((weights, tokenizer))
    })
    .await;
    let (weights, tokenizer_sha256) = match hashed {
        Ok(Ok(h)) => h,
        Ok(Err(e)) => {
            return ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response()
        }
        Err(e) => {
            return ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, e.to_string()).into_response()
        }
    };

    let model = ModelInfo {
        id: request.model.clone(),
        weights_scheme: weights.as_ref().map(|w| w.scheme),
        weights_sha256: weights.map(|w| w.sha256),
        tokenizer_sha256,
        quantization: None,
        context_length: config.context.map(|c| c as u64),
    };
    let engine = EngineInfo {
        version: env!("CARGO_PKG_VERSION").to_string(),
        revision: (GIT_REVISION != "unknown").then(|| GIT_REVISION.to_string()),
    };
    let result = receipt::run_suite(
        suite,
        engine,
        model,
        max_tokens,
        request.include_outputs,
        |prompt, n| generate(state.clone(), &defaults, &request.model, prompt, n),
    )
    .await;
    match result {
        Ok(r) => Json(r).into_response(),
        Err(e) => {
            ApiError::new(StatusCode::INTERNAL_SERVER_ERROR, format!("{e:#}")).into_response()
        }
    }
}
