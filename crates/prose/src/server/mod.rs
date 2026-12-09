use anyhow::Result;
use axum::{
    Router,
    extract::State,
    http::StatusCode,
    response::Json,
    routing::{get, post},
};
use serde::{Deserialize, Serialize};
use std::sync::Arc;
use tokio::net::TcpListener;

use crate::algorithms::{OptimizationParams, validate_optimization_params};
use crate::formatter::{format_document, validate_algorithm};
use crate::model::LoadedModel;
use crate::processors::validate_file_type;

#[derive(Clone)]
pub struct AppState {
    pub model: Arc<LoadedModel>,
    pub default_algorithm: String,
    pub default_params: OptimizationParams,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct FormatRequest {
    pub text: String,
    pub file_type: Option<String>,
    pub algorithm: Option<String>,
    pub min_tokens_per_line: Option<usize>,
    pub max_tokens_per_line: Option<usize>,
}

#[derive(Debug, Serialize)]
pub struct FormatResponse {
    pub text: String,
}

pub async fn run_server_with_defaults(
    model: LoadedModel,
    host: &str,
    port: u16,
    default_algorithm: String,
    default_params: OptimizationParams,
) -> Result<()> {
    let state = AppState {
        model: Arc::new(model),
        default_algorithm,
        default_params,
    };

    let app = Router::new()
        .route("/health", get(health_check))
        .route("/rewrap", post(format_handler))
        .route("/format", post(format_handler))
        .with_state(state);

    let addr = format!("{}:{}", host, port);
    println!("Prose HTTP server listening on http://{}", addr);

    let listener = TcpListener::bind(&addr).await?;
    axum::serve(listener, app).await?;

    Ok(())
}

async fn health_check() -> (StatusCode, &'static str) {
    (StatusCode::OK, "OK")
}

async fn format_handler(
    State(state): State<AppState>,
    Json(payload): Json<FormatRequest>,
) -> Result<Json<FormatResponse>, (StatusCode, String)> {
    let mut params = state.default_params.clone();
    if let Some(min) = payload.min_tokens_per_line {
        params.min_tokens_per_line = min;
    }
    if let Some(max) = payload.max_tokens_per_line {
        params.max_tokens_per_line = max;
    }
    validate_optimization_params(&params).map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;

    let algo = payload
        .algorithm
        .unwrap_or_else(|| state.default_algorithm.clone());

    validate_algorithm(&algo).map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
    if let Some(ref ft) = payload.file_type {
        validate_file_type(ft).map_err(|e| (StatusCode::BAD_REQUEST, e.to_string()))?;
    }

    let model = Arc::clone(&state.model);
    let formatted = tokio::task::spawn_blocking(move || {
        format_document(
            &model,
            &payload.text,
            payload.file_type.as_deref(),
            None,
            &algo,
            &params,
        )
    })
    .await
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?
    .map_err(|e| (StatusCode::INTERNAL_SERVER_ERROR, e.to_string()))?;

    Ok(Json(FormatResponse { text: formatted }))
}
