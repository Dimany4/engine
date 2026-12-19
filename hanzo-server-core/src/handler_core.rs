//! Core functionality for handlers.

use anyhow::{Context, Result};
use axum::{extract::Json, http::StatusCode, response::IntoResponse};
use hanzo_engine::{Request, Response};
use serde::Serialize;
use tokio::sync::mpsc::{channel, Receiver, Sender};

use crate::types::SharedState;

/// Default buffer size for the response channel used in streaming operations.
///
/// This constant defines the maximum number of response messages that can be buffered
/// in the channel before backpressure is applied. A larger buffer reduces the likelihood
/// of blocking but uses more memory.
pub const DEFAULT_CHANNEL_BUFFER_SIZE: usize = 10_000;

/// Trait for converting errors to HTTP responses with appropriate status codes.
pub(crate) trait ErrorToResponse: Serialize {
    /// Converts the error to an HTTP response with the specified status code.
    fn to_response(&self, code: StatusCode) -> axum::response::Response {
        let mut response = Json(self).into_response();
        *response.status_mut() = code;
        response
    }
}

/// Standard JSON error response structure.
#[derive(Serialize, Debug)]
pub(crate) struct JsonError {
    pub(crate) message: String,
}

impl JsonError {
    /// Creates a new JSON error with the specified message.
    pub(crate) fn new(message: String) -> Self {
        Self { message }
    }
}

impl std::fmt::Display for JsonError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.message)
    }
}

impl std::error::Error for JsonError {}

impl ErrorToResponse for JsonError {
    /// Every error body is OpenAI's envelope.
    fn to_response(&self, code: StatusCode) -> axum::response::Response {
        crate::error::ApiError::new(code, self.message.clone()).into_response()
    }
}

/// Internal error type for model-related errors with a descriptive message.
///
/// This struct wraps error messages from the underlying model and implements
/// the standard error traits for proper error handling and display.
#[derive(Debug)]
pub(crate) struct ModelErrorMessage(pub(crate) String);

impl std::fmt::Display for ModelErrorMessage {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}", self.0)
    }
}

impl std::error::Error for ModelErrorMessage {}

/// Creates a channel for response communication.
pub fn create_response_channel(
    buffer_size: Option<usize>,
) -> (Sender<Response>, Receiver<Response>) {
    let channel_buffer_size = buffer_size.unwrap_or(DEFAULT_CHANNEL_BUFFER_SIZE);
    channel(channel_buffer_size)
}

/// Sends a request to the model processing pipeline.
pub async fn send_request(state: &SharedState, request: Request) -> Result<()> {
    send_request_with_model(state, request, None).await
}

pub async fn send_request_with_model(
    state: &SharedState,
    request: Request,
    model_id: Option<&str>,
) -> Result<()> {
    send_request_on_load(state, request, model_id, None)
        .await
        .map(|_| ())
}

/// A false result means the caller's load precondition failed before dispatch.
pub(crate) async fn send_request_on_load(
    state: &SharedState,
    mut request: Request,
    model_id: Option<&str>,
    expected: Option<uuid::Uuid>,
) -> Result<bool> {
    if let (Some(mid), Request::Normal(req)) = (model_id, &mut request) {
        req.model_id = Some(mid.to_string());
    }
    let sender = match expected {
        Some(id) => {
            let Some(sender) = state
                .get_sender_if_load(model_id, id)
                .context("hanzo sender not available.")?
            else {
                return Ok(false);
            };
            sender
        }
        None => state
            .get_sender(model_id)
            .context("hanzo sender not available.")?,
    };

    sender
        .send(request)
        .await
        .context("Failed to send request to model pipeline")?;
    Ok(true)
}

/// Generic function to process non-streaming responses.
pub(crate) async fn base_process_non_streaming_response<R, M, E>(
    rx: &mut Receiver<Response>,
    state: SharedState,
    match_fn: M,
    error_handler: E,
) -> R
where
    M: FnOnce(SharedState, Response) -> R,
    E: FnOnce(SharedState, Box<dyn std::error::Error + Send + Sync + 'static>) -> R,
{
    loop {
        match rx.recv().await {
            Some(Response::AgenticToolCallProgress { .. }) => continue,
            Some(Response::AgenticToolApprovalRequired { .. }) => continue,
            Some(Response::File(_)) => continue,
            Some(response) => return match_fn(state, response),
            None => {
                let error = anyhow::Error::msg("No response received from the model.");
                return error_handler(state, error.into());
            }
        }
    }
}
