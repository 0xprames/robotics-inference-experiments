use axum::{
    Json, Router,
    body::Bytes,
    extract::DefaultBodyLimit,
    http::{HeaderMap, HeaderValue, StatusCode, header},
    response::IntoResponse,
    routing::{get, post},
};
use chrono::Utc;
use tracing::info;

use crate::{
    policy::{hold_chunk, is_late},
    protocol::Observation,
};

const MAX_REQUEST_BYTES: usize = 8 * 1024 * 1024;

pub fn router() -> Router {
    Router::new()
        .route("/livez", get(livez))
        .route("/readyz", get(readyz))
        .route("/v1/act", post(act))
        .layer(DefaultBodyLimit::max(MAX_REQUEST_BYTES))
        .layer(tower_http::trace::TraceLayer::new_for_http())
}

async fn livez() -> impl IntoResponse {
    (StatusCode::OK, "ok\n")
}

async fn readyz() -> impl IntoResponse {
    (StatusCode::OK, "ok\n")
}

async fn act(body: Bytes) -> impl IntoResponse {
    if body.is_empty() {
        return json_error(StatusCode::BAD_REQUEST, "invalid observation");
    }
    if body.len() > MAX_REQUEST_BYTES {
        return json_error(StatusCode::PAYLOAD_TOO_LARGE, "invalid body");
    }
    let observation: Observation = match serde_json::from_slice(&body) {
        Ok(observation) => observation,
        Err(_) => return json_error(StatusCode::BAD_REQUEST, "invalid observation"),
    };

    if is_late(&observation, Utc::now()) {
        info!(
            robot_id = %observation.robot_id,
            sequence = observation.sequence,
            "dropped late chunk"
        );
        let mut response_headers = HeaderMap::new();
        if let Ok(value) = HeaderValue::from_str(&observation.robot_id) {
            response_headers.insert("x-robot-id", value);
        }
        if let Ok(value) = HeaderValue::from_str(&observation.sequence.to_string()) {
            response_headers.insert("x-sequence", value);
        }
        return (StatusCode::NO_CONTENT, response_headers).into_response();
    }

    let chunk = hold_chunk(&observation);
    info!(
        robot_id = %chunk.robot_id,
        sequence = chunk.in_response_to_sequence,
        steps = chunk.steps.len(),
        "chunk"
    );
    (StatusCode::OK, Json(chunk)).into_response()
}

fn json_error(status: StatusCode, message: &'static str) -> axum::response::Response {
    (
        status,
        [(header::CONTENT_TYPE, "application/json")],
        format!("{{\"error\":\"{message}\"}}\n"),
    )
        .into_response()
}

#[cfg(test)]
mod tests {
    use axum::{
        body::Body,
        http::{Request, StatusCode},
    };
    use chrono::{Duration, Utc};
    use http_body_util::BodyExt;
    use serde_json::{Value, json};
    use tower::ServiceExt;

    use super::router;

    fn on_time_observation() -> Value {
        let now = Utc::now();
        json!({
            "robot_id": "arm-01",
            "sequence": 3,
            "captured_at": now,
            "deadline_at": now + Duration::seconds(1),
            "proprioception": { "joint_positions": [0.2] }
        })
    }

    fn late_observation() -> Value {
        let now = Utc::now();
        json!({
            "robot_id": "arm-01",
            "sequence": 4,
            "captured_at": now,
            "deadline_at": now - Duration::seconds(1),
            "proprioception": { "joint_positions": [0.2] }
        })
    }

    async fn post_act(payload: Value) -> (StatusCode, Vec<u8>) {
        let response = router()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/act")
                    .header("content-type", "application/json")
                    .body(Body::from(payload.to_string()))
                    .unwrap(),
            )
            .await
            .unwrap();
        let status = response.status();
        let body = response.into_body().collect().await.unwrap().to_bytes();
        (status, body.to_vec())
    }

    #[tokio::test]
    async fn on_time_returns_chunk() {
        let (status, body) = post_act(on_time_observation()).await;
        assert_eq!(status, StatusCode::OK);
        let chunk: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(chunk["in_response_to_sequence"], 3);
        assert_eq!(chunk["steps"][0]["joint_positions"][0], 0.2);
        assert!(!String::from_utf8_lossy(&body).contains("jpeg"));
        assert!(chunk.get("upstream").is_none());
    }

    #[tokio::test]
    async fn late_returns_204() {
        let (status, body) = post_act(late_observation()).await;
        assert_eq!(status, StatusCode::NO_CONTENT);
        assert!(body.is_empty());
    }

    #[tokio::test]
    async fn rejects_an_upstream_field() {
        let mut payload = on_time_observation();
        payload["upstream"] = json!("https://hosted-policy.example");
        let (status, _) = post_act(payload).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn livez_is_ok() {
        let response = router()
            .oneshot(
                Request::builder()
                    .uri("/livez")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
    }
}
