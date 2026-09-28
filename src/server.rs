use std::future::Future;
use std::sync::Arc;

use axum::{
    Json, Router,
    body::Bytes,
    extract::{DefaultBodyLimit, State},
    http::{HeaderMap, HeaderValue, StatusCode, header},
    response::IntoResponse,
    routing::{get, post},
};
use chrono::Utc;
use tokio::net::TcpListener;
use tracing::info;

use crate::admission::Decision;
use crate::app::App;
use crate::batcher::{ActOutcome, SubmitError};
use crate::config::Config;
use crate::policy::{HoldPolicy, Policy, fail_closed};
use crate::protocol::{
    FrameError, JointError, Observation, RobotIdError, check_frames, check_joints, check_robot_id,
};
use crate::report::ReportTls;
use crate::ros2::{Ros2Beat, Ros2Error, chunk_to_joint_trajectory, observation_from_ros2};
use crate::tls::serve_http_tls;

const MAX_REQUEST_BYTES: usize = 8 * 1024 * 1024;

pub fn router(config: Config) -> Router {
    router_with_policy(config, Arc::new(HoldPolicy::default()))
}

pub fn router_with_policy(config: Config, policy: Arc<dyn Policy>) -> Router {
    router_from_app(App::new(config, policy))
}

pub fn router_from_app(app: App) -> Router {
    Router::new()
        .route("/livez", get(livez))
        .route("/readyz", get(readyz))
        .route("/metrics", get(metrics))
        .route("/v1/act", post(act))
        .route("/v1/ros2", post(ros2))
        .layer(DefaultBodyLimit::max(MAX_REQUEST_BYTES))
        .layer(tower_http::trace::TraceLayer::new_for_http())
        .with_state(app)
}

pub async fn serve_http(
    listener: TcpListener,
    app: Router,
    shutdown: impl Future<Output = ()> + Send + 'static,
    tls: Option<ReportTls>,
) -> std::io::Result<()> {
    match tls {
        Some(tls) => serve_http_tls(listener, app, &tls, shutdown).await,
        None => {
            axum::serve(listener, app)
                .with_graceful_shutdown(shutdown)
                .await
        }
    }
}

async fn livez() -> impl IntoResponse {
    (StatusCode::OK, "ok\n")
}

async fn readyz(State(app): State<App>) -> impl IntoResponse {
    if app.policy.ready().await {
        (StatusCode::OK, "ok\n").into_response()
    } else {
        (StatusCode::SERVICE_UNAVAILABLE, "not ready\n").into_response()
    }
}

async fn metrics(State(app): State<App>) -> impl IntoResponse {
    (
        [(header::CONTENT_TYPE, "text/plain; version=0.0.4")],
        app.metrics.prometheus(app.admission.admitted()),
    )
}

async fn act(State(app): State<App>, body: Bytes) -> impl IntoResponse {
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
    match handle_act(&app, observation).await {
        ActResult::Chunk(chunk) => (StatusCode::OK, Json(chunk)).into_response(),
        ActResult::Late { robot_id, sequence } => late_response(&robot_id, sequence),
        ActResult::Error(status, message) => json_error(status, message),
    }
}

async fn ros2(State(app): State<App>, body: Bytes) -> impl IntoResponse {
    if body.is_empty() {
        return json_error(StatusCode::BAD_REQUEST, "invalid ros2 beat");
    }
    if body.len() > MAX_REQUEST_BYTES {
        return json_error(StatusCode::PAYLOAD_TOO_LARGE, "invalid body");
    }
    let beat: Ros2Beat = match serde_json::from_slice(&body) {
        Ok(beat) => beat,
        Err(_) => return json_error(StatusCode::BAD_REQUEST, "invalid ros2 beat"),
    };
    let names = beat.joint_state.name.clone();
    let observation = match observation_from_ros2(&beat, Utc::now()) {
        Ok(observation) => observation,
        Err(Ros2Error::ImageUrl) => {
            return json_error(StatusCode::BAD_REQUEST, "image url not allowed");
        }
        Err(Ros2Error::ImageFormat) => return json_error(StatusCode::BAD_REQUEST, "jpeg only"),
        Err(Ros2Error::InvalidBeat) => {
            return json_error(StatusCode::BAD_REQUEST, "invalid ros2 beat");
        }
    };
    match handle_act(&app, observation).await {
        ActResult::Chunk(chunk) => (
            StatusCode::OK,
            Json(chunk_to_joint_trajectory(&chunk, &names)),
        )
            .into_response(),
        ActResult::Late { robot_id, sequence } => late_response(&robot_id, sequence),
        ActResult::Error(status, message) => json_error(status, message),
    }
}

enum ActResult {
    Chunk(crate::protocol::ActionChunk),
    Late { robot_id: String, sequence: u64 },
    Error(StatusCode, &'static str),
}

async fn handle_act(app: &App, observation: Observation) -> ActResult {
    if let Err(error) = check_robot_id(&observation.robot_id, app.config.max_robot_id_bytes()) {
        let message = match error {
            RobotIdError::Empty => "robot_id required",
            RobotIdError::TooLong => "robot_id too long",
        };
        return ActResult::Error(StatusCode::BAD_REQUEST, message);
    }
    if fail_closed(
        &observation,
        Utc::now(),
        app.config.max_age,
        app.config.max_horizon,
    ) {
        info!(
            robot_id = %observation.robot_id,
            sequence = observation.sequence,
            "dropped late chunk"
        );
        app.metrics.record_drop();
        return ActResult::Late {
            robot_id: observation.robot_id,
            sequence: observation.sequence,
        };
    }

    if let Err(error) = check_frames(
        &observation,
        app.config.max_cameras,
        app.config.max_jpeg_bytes,
    ) {
        let message = match error {
            FrameError::TooManyCameras => "too many cameras",
            FrameError::JpegTooLarge => "jpeg too large",
            FrameError::JpegInvalid => "invalid jpeg",
        };
        return ActResult::Error(StatusCode::BAD_REQUEST, message);
    }

    if let Err(error) = check_joints(&observation, app.config.max_joints()) {
        let message = match error {
            JointError::TooMany => "too many joints",
            JointError::NonFinite => "non-finite joints",
        };
        return ActResult::Error(StatusCode::BAD_REQUEST, message);
    }

    if app.admission.check(&observation.robot_id) == Decision::Deny {
        info!(
            robot_id = %observation.robot_id,
            admitted = app.admission.admitted(),
            "refused robot; p99 over budget"
        );
        app.metrics.record_admit_denied();
        return ActResult::Error(StatusCode::SERVICE_UNAVAILABLE, "p99 over budget");
    }

    if !app
        .admission
        .accept_sequence(&observation.robot_id, observation.sequence)
    {
        info!(
            robot_id = %observation.robot_id,
            sequence = observation.sequence,
            "dropped rewound sequence"
        );
        app.metrics.record_rewind();
        return ActResult::Late {
            robot_id: observation.robot_id,
            sequence: observation.sequence,
        };
    }

    let robot_id = observation.robot_id.clone();
    let sequence = observation.sequence;
    match app.batcher.submit(observation).await {
        Ok(ActOutcome::Chunk(chunk)) => ActResult::Chunk(chunk),
        Ok(ActOutcome::Late { robot_id, sequence }) => ActResult::Late { robot_id, sequence },
        Err(SubmitError::Backpressure) | Err(SubmitError::Canceled) => {
            app.metrics.record_backpressure();
            ActResult::Late { robot_id, sequence }
        }
    }
}

fn late_response(robot_id: &str, sequence: u64) -> axum::response::Response {
    let mut response_headers = HeaderMap::new();
    if let Ok(value) = HeaderValue::from_str(robot_id) {
        response_headers.insert("x-robot-id", value);
    }
    if let Ok(value) = HeaderValue::from_str(&sequence.to_string()) {
        response_headers.insert("x-sequence", value);
    }
    (StatusCode::NO_CONTENT, response_headers).into_response()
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
    use std::sync::Arc;
    use std::time::Duration;

    use axum::{
        body::Body,
        http::{Request, StatusCode},
    };
    use chrono::{Duration as ChronoDuration, Utc};
    use http_body_util::BodyExt;
    use serde_json::{Value, json};
    use tower::ServiceExt;

    use super::{router, router_from_app, router_with_policy};
    use crate::app::App;
    use crate::config::Config;
    use crate::policy::HoldPolicy;

    fn on_time_observation(robot_id: &str, sequence: u64) -> Value {
        let now = Utc::now();
        json!({
            "robot_id": robot_id,
            "sequence": sequence,
            "captured_at": now,
            "deadline_at": now + ChronoDuration::seconds(1),
            "proprioception": { "joint_positions": [0.2] }
        })
    }

    fn observation_due_in(robot_id: &str, sequence: u64, deadline: ChronoDuration) -> Value {
        let now = Utc::now();
        json!({
            "robot_id": robot_id,
            "sequence": sequence,
            "captured_at": now,
            "deadline_at": now + deadline,
            "proprioception": { "joint_positions": [0.2] }
        })
    }

    fn late_observation() -> Value {
        let now = Utc::now();
        json!({
            "robot_id": "arm-01",
            "sequence": 4,
            "captured_at": now,
            "deadline_at": now - ChronoDuration::seconds(1),
            "proprioception": { "joint_positions": [0.2] }
        })
    }

    fn test_config() -> Config {
        Config {
            batch_window: Duration::from_millis(5),
            radio_budget: Duration::ZERO,
            max_batch: 8,
            admit_p99: Duration::from_millis(100),
            min_samples: 0,
            warmup_robots: 8,
            queue_depth: 32,
            policy_timeout: Duration::from_millis(200),
            max_cameras: 8,
            max_jpeg_bytes: 512 * 1024,
            robot_idle: Duration::ZERO,
            max_age: Duration::ZERO,
            max_horizon: Duration::ZERO,
            max_joints: 32,
            max_steps: 16,
            max_sequence_jump: 0,
            max_robot_id_bytes: 64,
        }
    }

    async fn post_act_on(app: axum::Router, payload: Value) -> (StatusCode, Vec<u8>) {
        let response = app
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

    async fn post_act(payload: Value) -> (StatusCode, Vec<u8>) {
        post_act_on(router(test_config()), payload).await
    }

    fn ros2_beat(robot_id: &str, sequence: u64, deadline_ms: u64) -> Value {
        json!({
            "robot_id": robot_id,
            "sequence": sequence,
            "deadline_ms": deadline_ms,
            "joint_state": {
                "name": ["j0"],
                "position": [0.2]
            }
        })
    }

    async fn post_ros2(payload: Value) -> (StatusCode, Vec<u8>) {
        let response = router(test_config())
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/ros2")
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
        let (status, body) = post_act(on_time_observation("arm-01", 3)).await;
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
    async fn future_captured_at_is_system1() {
        let now = Utc::now();
        let (status, body) = post_act(json!({
            "robot_id": "arm-01",
            "sequence": 1,
            "captured_at": now + ChronoDuration::seconds(2),
            "deadline_at": now + ChronoDuration::seconds(5),
            "proprioception": { "joint_positions": [0.2] }
        }))
        .await;
        assert_eq!(status, StatusCode::NO_CONTENT);
        assert!(body.is_empty());
    }

    #[tokio::test]
    async fn old_captured_at_is_system1() {
        let now = Utc::now();
        let (status, body) = post_act_on(
            router(Config {
                max_age: Duration::from_millis(20),
                warmup_robots: 8,
                ..test_config()
            }),
            json!({
                "robot_id": "arm-01",
                "sequence": 1,
                "captured_at": now - ChronoDuration::milliseconds(80),
                "deadline_at": now + ChronoDuration::seconds(1),
                "proprioception": { "joint_positions": [0.2] }
            }),
        )
        .await;
        assert_eq!(status, StatusCode::NO_CONTENT);
        assert!(body.is_empty());
    }

    #[tokio::test]
    async fn far_deadline_is_system1() {
        let now = Utc::now();
        let (status, body) = post_act_on(
            router(Config {
                max_horizon: Duration::from_millis(250),
                warmup_robots: 8,
                ..test_config()
            }),
            json!({
                "robot_id": "arm-01",
                "sequence": 1,
                "captured_at": now,
                "deadline_at": now + ChronoDuration::seconds(5),
                "proprioception": { "joint_positions": [0.2] }
            }),
        )
        .await;
        assert_eq!(status, StatusCode::NO_CONTENT);
        assert!(body.is_empty());
    }

    #[tokio::test]
    async fn ros2_beat_returns_a_trajectory() {
        let (status, body) = post_ros2(ros2_beat("arm-01", 3, 80)).await;
        assert_eq!(status, StatusCode::OK);
        let trajectory: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(trajectory["joint_names"][0], "j0");
        assert_eq!(trajectory["points"][0]["positions"][0], 0.2);
        assert!(trajectory.get("robot_id").is_none());
        assert!(trajectory.get("steps").is_none());
        assert!(!String::from_utf8_lossy(&body).contains("arm-01"));
        assert!(!String::from_utf8_lossy(&body).contains("jpeg"));
    }

    #[tokio::test]
    async fn late_ros2_beat_is_system1() {
        let (status, body) = post_ros2(json!({
            "robot_id": "arm-01",
            "sequence": 1,
            "deadline_ms": 1,
            "joint_state": {
                "header": { "stamp": { "sec": 1, "nanosec": 0 } },
                "position": [0.2]
            }
        }))
        .await;
        assert_eq!(status, StatusCode::NO_CONTENT);
        assert!(body.is_empty());
    }

    #[tokio::test]
    async fn ros2_image_url_is_rejected() {
        let (status, body) = post_ros2(json!({
            "robot_id": "arm-01",
            "sequence": 1,
            "deadline_ms": 80,
            "joint_state": { "position": [0.2] },
            "images": [{
                "format": "jpeg",
                "data": "https://cdn.example/cam.jpg"
            }]
        }))
        .await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(!String::from_utf8_lossy(&body).contains("cdn.example"));
    }

    #[tokio::test]
    async fn rewound_sequence_is_system1() {
        let app = router(test_config());
        let (status, _) = post_act_on(app.clone(), on_time_observation("arm-01", 2)).await;
        assert_eq!(status, StatusCode::OK);
        let (status, body) = post_act_on(app.clone(), on_time_observation("arm-01", 1)).await;
        assert_eq!(status, StatusCode::NO_CONTENT);
        assert!(body.is_empty());
        let (status, _) = post_act_on(app.clone(), on_time_observation("arm-01", 2)).await;
        assert_eq!(status, StatusCode::NO_CONTENT);
        let (status, _) = post_act_on(app.clone(), on_time_observation("arm-01", 3)).await;
        assert_eq!(status, StatusCode::OK);

        let metrics = app
            .oneshot(
                Request::builder()
                    .uri("/metrics")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let text = String::from_utf8(
            metrics
                .into_body()
                .collect()
                .await
                .unwrap()
                .to_bytes()
                .to_vec(),
        )
        .unwrap();
        assert!(text.contains("robot_inference_rewound_total 2"));
        assert!(!text.contains("arm-"));
        assert!(!text.contains("jpeg"));
    }

    #[tokio::test]
    async fn sequence_jump_is_system1() {
        let app = router(Config {
            max_sequence_jump: 8,
            ..test_config()
        });
        let (status, _) = post_act_on(app.clone(), on_time_observation("arm-01", 2)).await;
        assert_eq!(status, StatusCode::OK);
        let (status, body) = post_act_on(app.clone(), on_time_observation("arm-01", 11)).await;
        assert_eq!(status, StatusCode::NO_CONTENT);
        assert!(body.is_empty());
        let (status, _) = post_act_on(app.clone(), on_time_observation("arm-01", 10)).await;
        assert_eq!(status, StatusCode::OK);

        let metrics = app
            .oneshot(
                Request::builder()
                    .uri("/metrics")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let text = String::from_utf8(
            metrics
                .into_body()
                .collect()
                .await
                .unwrap()
                .to_bytes()
                .to_vec(),
        )
        .unwrap();
        assert!(text.contains("robot_inference_rewound_total 1"));
        assert!(!text.contains("arm-"));
    }

    #[tokio::test]
    async fn rejects_an_upstream_field() {
        let mut payload = on_time_observation("arm-01", 3);
        payload["upstream"] = json!("https://hosted-policy.example");
        let (status, _) = post_act(payload).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn livez_is_ok() {
        let response = router(test_config())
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

    #[tokio::test]
    async fn two_robots_share_one_batch() {
        let app = router(Config {
            batch_window: Duration::from_millis(40),
            ..test_config()
        });
        let left = app.clone().oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/act")
                .header("content-type", "application/json")
                .body(Body::from(on_time_observation("arm-01", 1).to_string()))
                .unwrap(),
        );
        let right = app.clone().oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/act")
                .header("content-type", "application/json")
                .body(Body::from(on_time_observation("arm-02", 1).to_string()))
                .unwrap(),
        );
        let (left, right) = tokio::join!(left, right);
        assert_eq!(left.unwrap().status(), StatusCode::OK);
        assert_eq!(right.unwrap().status(), StatusCode::OK);

        let metrics = app
            .oneshot(
                Request::builder()
                    .uri("/metrics")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let body = metrics.into_body().collect().await.unwrap().to_bytes();
        let text = String::from_utf8(body.to_vec()).unwrap();
        assert!(text.contains("robot_inference_last_batch_size 2"));
        assert!(text.contains("quantile=\"0.99\""));
        assert!(!text.contains("jpeg"));
        assert!(!text.contains("joint_positions"));
        assert!(!text.contains("0.2"));
    }

    #[tokio::test]
    async fn tight_deadline_closes_the_batch_window() {
        let app = router(Config {
            batch_window: Duration::from_millis(80),
            warmup_robots: 8,
            ..test_config()
        });
        let first = tokio::spawn({
            let app = app.clone();
            async move {
                post_act_on(
                    app,
                    observation_due_in("arm-01", 1, ChronoDuration::milliseconds(8)),
                )
                .await
            }
        });
        tokio::time::sleep(Duration::from_millis(25)).await;
        let (status, _) = post_act_on(app.clone(), on_time_observation("arm-02", 1)).await;
        assert_eq!(status, StatusCode::OK);
        let _ = first.await.unwrap();

        let metrics = app
            .oneshot(
                Request::builder()
                    .uri("/metrics")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let text = String::from_utf8(
            metrics
                .into_body()
                .collect()
                .await
                .unwrap()
                .to_bytes()
                .to_vec(),
        )
        .unwrap();
        assert!(text.contains("robot_inference_last_batch_size 1"));
        assert!(!text.contains("robot_inference_last_batch_size 2"));
    }

    #[tokio::test]
    async fn radio_budget_closes_the_batch_window() {
        let app = router(Config {
            batch_window: Duration::from_millis(80),
            radio_budget: Duration::from_millis(30),
            warmup_robots: 8,
            ..test_config()
        });
        let first = tokio::spawn({
            let app = app.clone();
            async move {
                post_act_on(
                    app,
                    observation_due_in("arm-01", 1, ChronoDuration::milliseconds(40)),
                )
                .await
            }
        });
        tokio::time::sleep(Duration::from_millis(25)).await;
        let (status, _) = post_act_on(app.clone(), on_time_observation("arm-02", 1)).await;
        assert_eq!(status, StatusCode::OK);
        let _ = first.await.unwrap();

        let metrics = app
            .oneshot(
                Request::builder()
                    .uri("/metrics")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let text = String::from_utf8(
            metrics
                .into_body()
                .collect()
                .await
                .unwrap()
                .to_bytes()
                .to_vec(),
        )
        .unwrap();
        assert!(text.contains("robot_inference_last_batch_size 1"));
        assert!(!text.contains("robot_inference_last_batch_size 2"));
    }

    #[tokio::test]
    async fn radio_budget_drops_a_chunk_that_cannot_make_the_hop() {
        let (status, body) = post_act_on(
            router(Config {
                batch_window: Duration::from_millis(1),
                radio_budget: Duration::from_millis(30),
                warmup_robots: 8,
                ..test_config()
            }),
            observation_due_in("arm-01", 1, ChronoDuration::milliseconds(20)),
        )
        .await;
        assert_eq!(status, StatusCode::NO_CONTENT);
        assert!(body.is_empty());
    }

    #[tokio::test]
    async fn tight_deadline_is_inferred_before_a_slack_waiter() {
        let entered = Arc::new(tokio::sync::Notify::new());
        let hold = Arc::new(tokio::sync::Mutex::new(()));
        let order = Arc::new(std::sync::Mutex::new(Vec::new()));
        let guard = hold.lock().await;
        let app_state = App::new(
            Config {
                max_batch: 1,
                queue_depth: 4,
                batch_window: Duration::from_millis(1),
                warmup_robots: 8,
                ..test_config()
            },
            Arc::new(crate::policy::RecordPolicy {
                entered: Arc::clone(&entered),
                hold: Arc::clone(&hold),
                order: Arc::clone(&order),
            }),
        );
        let app = router_from_app(app_state);

        let first = tokio::spawn({
            let app = app.clone();
            async move { post_act_on(app, on_time_observation("arm-hold", 1)).await }
        });
        entered.notified().await;

        let slack = tokio::spawn({
            let app = app.clone();
            async move {
                post_act_on(
                    app,
                    observation_due_in("arm-slack", 1, ChronoDuration::seconds(2)),
                )
                .await
            }
        });
        tokio::time::sleep(Duration::from_millis(10)).await;
        let tight = tokio::spawn({
            let app = app.clone();
            async move {
                post_act_on(
                    app,
                    observation_due_in("arm-tight", 1, ChronoDuration::milliseconds(80)),
                )
                .await
            }
        });
        tokio::time::sleep(Duration::from_millis(15)).await;
        drop(guard);

        let (first_status, _) = first.await.unwrap();
        let (tight_status, _) = tight.await.unwrap();
        let (slack_status, _) = slack.await.unwrap();
        assert_eq!(first_status, StatusCode::OK);
        assert_eq!(tight_status, StatusCode::OK);
        assert_eq!(slack_status, StatusCode::OK);
        assert_eq!(
            *order.lock().unwrap(),
            vec![
                "arm-hold".to_string(),
                "arm-tight".to_string(),
                "arm-slack".to_string()
            ]
        );
    }

    #[tokio::test]
    async fn short_interval_is_inferred_before_a_slack_deadline() {
        let entered = Arc::new(tokio::sync::Notify::new());
        let hold = Arc::new(tokio::sync::Mutex::new(()));
        let order = Arc::new(std::sync::Mutex::new(Vec::new()));
        let guard = hold.lock().await;
        let app_state = App::new(
            Config {
                max_batch: 1,
                queue_depth: 4,
                batch_window: Duration::from_millis(1),
                warmup_robots: 8,
                ..test_config()
            },
            Arc::new(crate::policy::RecordPolicy {
                entered: Arc::clone(&entered),
                hold: Arc::clone(&hold),
                order: Arc::clone(&order),
            }),
        );
        let app = router_from_app(app_state);

        let first = tokio::spawn({
            let app = app.clone();
            async move { post_act_on(app, on_time_observation("arm-hold", 1)).await }
        });
        entered.notified().await;

        let slack = tokio::spawn({
            let app = app.clone();
            async move {
                post_act_on(
                    app,
                    observation_due_in("arm-slack", 1, ChronoDuration::seconds(2)),
                )
                .await
            }
        });
        tokio::time::sleep(Duration::from_millis(10)).await;
        let mut need = observation_due_in("arm-need", 1, ChronoDuration::seconds(2));
        need["last_interval_ms"] = json!(20);
        let tight = tokio::spawn({
            let app = app.clone();
            async move { post_act_on(app, need).await }
        });
        tokio::time::sleep(Duration::from_millis(15)).await;
        drop(guard);

        let (first_status, _) = first.await.unwrap();
        let (tight_status, _) = tight.await.unwrap();
        let (slack_status, _) = slack.await.unwrap();
        assert_eq!(first_status, StatusCode::OK);
        assert_eq!(tight_status, StatusCode::OK);
        assert_eq!(slack_status, StatusCode::OK);
        assert_eq!(
            *order.lock().unwrap(),
            vec![
                "arm-hold".to_string(),
                "arm-need".to_string(),
                "arm-slack".to_string()
            ]
        );
    }

    #[tokio::test]
    async fn second_robot_denied_until_p99_holds() {
        let slow = HoldPolicy {
            delay: Duration::from_millis(30),
        };
        let app = router_with_policy(
            Config {
                batch_window: Duration::from_millis(1),
                warmup_robots: 1,
                min_samples: 1,
                admit_p99: Duration::from_millis(10),
                ..test_config()
            },
            Arc::new(slow),
        );

        let (status, _) = post_act_on(app.clone(), on_time_observation("arm-01", 1)).await;
        assert_eq!(status, StatusCode::OK);

        let (status, body) = post_act_on(app.clone(), on_time_observation("arm-02", 1)).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
        assert!(String::from_utf8_lossy(&body).contains("p99 over budget"));

        let metrics = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/metrics")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let text = String::from_utf8(
            metrics
                .into_body()
                .collect()
                .await
                .unwrap()
                .to_bytes()
                .to_vec(),
        )
        .unwrap();
        assert!(text.contains("robot_inference_admit_denied_total 1"));
        assert!(!text.contains("arm-"));

        let (status, _) = post_act_on(app, on_time_observation("arm-01", 2)).await;
        assert_eq!(status, StatusCode::OK);
    }

    #[tokio::test]
    async fn idle_robot_frees_the_warmup_slot() {
        let app = router(Config {
            warmup_robots: 1,
            min_samples: 1000,
            robot_idle: Duration::from_millis(40),
            batch_window: Duration::from_millis(1),
            ..test_config()
        });

        let (status, _) = post_act_on(app.clone(), on_time_observation("arm-01", 1)).await;
        assert_eq!(status, StatusCode::OK);

        let (status, _) = post_act_on(app.clone(), on_time_observation("arm-02", 1)).await;
        assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);

        tokio::time::sleep(Duration::from_millis(50)).await;
        let (status, _) = post_act_on(app, on_time_observation("arm-02", 1)).await;
        assert_eq!(status, StatusCode::OK);
    }

    #[tokio::test]
    async fn full_queue_is_system1() {
        let entered = Arc::new(tokio::sync::Notify::new());
        let hold = Arc::new(tokio::sync::Mutex::new(()));
        let guard = hold.lock().await;
        let app_state = App::new(
            Config {
                queue_depth: 1,
                batch_window: Duration::from_millis(1),
                warmup_robots: 8,
                ..test_config()
            },
            Arc::new(crate::policy::GatePolicy {
                entered: Arc::clone(&entered),
                hold: Arc::clone(&hold),
            }),
        );
        let app = router_from_app(app_state.clone());

        let first = tokio::spawn({
            let app = app.clone();
            async move { post_act_on(app, on_time_observation("arm-01", 1)).await }
        });
        entered.notified().await;

        let extras: Vec<_> = (2..=6)
            .map(|i| {
                let app = app.clone();
                tokio::spawn(async move {
                    post_act_on(app, on_time_observation(&format!("arm-{i:02}"), 1)).await
                })
            })
            .collect();
        let deadline = tokio::time::Instant::now() + Duration::from_secs(1);
        loop {
            if app_state.metrics.snapshot().backpressure >= 1 {
                break;
            }
            if tokio::time::Instant::now() > deadline {
                panic!("queue never overflowed");
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        drop(guard);

        let (first_status, _) = first.await.unwrap();
        assert_eq!(first_status, StatusCode::OK);
        let mut overflow = 0;
        for extra in extras {
            let (status, body) = extra.await.unwrap();
            if status == StatusCode::NO_CONTENT {
                overflow += 1;
                assert!(body.is_empty());
            } else {
                assert_eq!(status, StatusCode::OK);
            }
        }
        assert!(overflow >= 1);

        let metrics = app
            .oneshot(
                Request::builder()
                    .uri("/metrics")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let text = String::from_utf8(
            metrics
                .into_body()
                .collect()
                .await
                .unwrap()
                .to_bytes()
                .to_vec(),
        )
        .unwrap();
        assert!(text.contains("robot_inference_backpressure_total"));
        assert!(!text.contains("robot_inference_backpressure_total 0"));
        assert!(!text.contains("arm-"));
    }

    #[tokio::test]
    async fn a_flood_does_not_starve_another_robot() {
        let entered = Arc::new(tokio::sync::Notify::new());
        let hold = Arc::new(tokio::sync::Mutex::new(()));
        let guard = hold.lock().await;
        let app_state = App::new(
            Config {
                queue_depth: 2,
                batch_window: Duration::from_millis(1),
                warmup_robots: 8,
                ..test_config()
            },
            Arc::new(crate::policy::GatePolicy {
                entered: Arc::clone(&entered),
                hold: Arc::clone(&hold),
            }),
        );
        let app = router_from_app(app_state.clone());

        let first = tokio::spawn({
            let app = app.clone();
            async move { post_act_on(app, on_time_observation("arm-01", 1)).await }
        });
        entered.notified().await;

        let extras: Vec<_> = (2..=8)
            .map(|sequence| {
                let app = app.clone();
                tokio::spawn(async move {
                    post_act_on(app, on_time_observation("arm-01", sequence)).await
                })
            })
            .collect();
        tokio::time::sleep(Duration::from_millis(20)).await;
        let other = tokio::spawn({
            let app = app.clone();
            async move { post_act_on(app, on_time_observation("arm-02", 1)).await }
        });
        tokio::time::sleep(Duration::from_millis(20)).await;
        drop(guard);

        let (first_status, _) = first.await.unwrap();
        assert_eq!(first_status, StatusCode::OK);
        let (other_status, _) = other.await.unwrap();
        assert_eq!(other_status, StatusCode::OK);

        let mut superseded = 0;
        for extra in extras {
            let (status, body) = extra.await.unwrap();
            if status == StatusCode::NO_CONTENT {
                superseded += 1;
                assert!(body.is_empty());
            } else {
                assert_eq!(status, StatusCode::OK);
            }
        }
        assert!(superseded >= 1);

        let metrics = app
            .oneshot(
                Request::builder()
                    .uri("/metrics")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        let text = String::from_utf8(
            metrics
                .into_body()
                .collect()
                .await
                .unwrap()
                .to_bytes()
                .to_vec(),
        )
        .unwrap();
        assert!(text.contains("robot_inference_superseded_total"));
        assert!(!text.contains("robot_inference_superseded_total 0"));
        assert!(!text.contains("arm-"));
    }

    #[tokio::test]
    async fn readyz_is_ok_for_hold_policy() {
        let response = router(test_config())
            .oneshot(
                Request::builder()
                    .uri("/readyz")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(response.status(), StatusCode::OK);
    }

    #[tokio::test]
    async fn slow_policy_over_budget_is_dropped() {
        let slow = HoldPolicy {
            delay: Duration::from_millis(50),
        };
        let app = router_with_policy(
            Config {
                policy_timeout: Duration::from_millis(5),
                batch_window: Duration::from_millis(1),
                ..test_config()
            },
            Arc::new(slow),
        );
        let (status, body) = post_act_on(app, on_time_observation("arm-01", 1)).await;
        assert_eq!(status, StatusCode::NO_CONTENT);
        assert!(body.is_empty());
    }

    #[tokio::test]
    async fn long_chunk_is_trimmed_to_the_remaining_deadline() {
        let app = router_with_policy(
            Config {
                batch_window: Duration::from_millis(1),
                warmup_robots: 8,
                ..test_config()
            },
            Arc::new(crate::policy::LongChunkPolicy {
                steps: 4,
                duration_ms: 50,
            }),
        );
        let (status, body) = post_act_on(
            app,
            observation_due_in("arm-01", 1, ChronoDuration::milliseconds(80)),
        )
        .await;
        assert_eq!(status, StatusCode::OK);
        let chunk: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(chunk["steps"].as_array().unwrap().len(), 1);
        assert_eq!(chunk["steps"][0]["duration_ms"], 50);
    }

    #[tokio::test]
    async fn long_chunk_is_capped_to_max_steps() {
        let app = router_with_policy(
            Config {
                batch_window: Duration::from_millis(1),
                warmup_robots: 8,
                max_steps: 2,
                ..test_config()
            },
            Arc::new(crate::policy::LongChunkPolicy {
                steps: 8,
                duration_ms: 5,
            }),
        );
        let (status, body) = post_act_on(app, on_time_observation("arm-01", 1)).await;
        assert_eq!(status, StatusCode::OK);
        let chunk: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(chunk["steps"].as_array().unwrap().len(), 2);
    }

    #[tokio::test]
    async fn http_sidecar_feeds_chunks() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(
                listener,
                axum::Router::new()
                    .route("/readyz", axum::routing::get(|| async { "ok\n" }))
                    .route(
                        "/v1/infer",
                        axum::routing::post(
                            |axum::Json(request): axum::Json<crate::protocol::InferRequest>| async move {
                                let chunks = request
                                    .observations
                                    .iter()
                                    .map(|observation| {
                                        let mut chunk = crate::policy::hold_chunk(observation);
                                        chunk.steps[0].joint_positions = vec![9.0];
                                        chunk
                                    })
                                    .collect();
                                axum::Json(crate::protocol::InferResponse { chunks })
                            },
                        ),
                    ),
            )
            .await
            .unwrap();
        });
        let policy = crate::HttpPolicy::new(&format!("http://{addr}/v1/infer")).unwrap();
        let app = router_with_policy(test_config(), Arc::new(policy));
        let ready = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/readyz")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(ready.status(), StatusCode::OK);
        let (status, body) = post_act_on(app, on_time_observation("arm-01", 3)).await;
        assert_eq!(status, StatusCode::OK);
        let chunk: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(chunk["steps"][0]["joint_positions"][0], 9.0);
    }

    #[tokio::test]
    async fn missing_sidecar_fails_ready_and_drops_act() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        drop(listener);
        let policy = crate::HttpPolicy::new(&format!("http://{addr}/v1/infer")).unwrap();
        let app = router_with_policy(
            Config {
                policy_timeout: Duration::from_millis(30),
                ..test_config()
            },
            Arc::new(policy),
        );
        let ready = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/readyz")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(ready.status(), StatusCode::SERVICE_UNAVAILABLE);
        let live = app
            .clone()
            .oneshot(
                Request::builder()
                    .uri("/livez")
                    .body(Body::empty())
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(live.status(), StatusCode::OK);
        let (status, body) = post_act_on(app, on_time_observation("arm-01", 1)).await;
        assert_eq!(status, StatusCode::NO_CONTENT);
        assert!(body.is_empty());
    }

    #[tokio::test]
    async fn expired_chunk_is_dropped() {
        struct StalePolicy;

        #[async_trait::async_trait]
        impl crate::policy::Policy for StalePolicy {
            async fn infer_batch(
                &self,
                observations: &[crate::protocol::Observation],
                _timeout: Duration,
            ) -> Vec<crate::protocol::ActionChunk> {
                observations
                    .iter()
                    .map(|observation| {
                        let mut chunk = crate::policy::hold_chunk(observation);
                        chunk.valid_until = Utc::now() - ChronoDuration::seconds(1);
                        chunk
                    })
                    .collect()
            }
        }

        let app = router_with_policy(test_config(), Arc::new(StalePolicy));
        let (status, body) = post_act_on(app, on_time_observation("arm-01", 1)).await;
        assert_eq!(status, StatusCode::NO_CONTENT);
        assert!(body.is_empty());
    }

    #[tokio::test]
    async fn too_many_cameras_are_rejected() {
        let mut payload = on_time_observation("arm-01", 1);
        payload["cameras"] = json!([
            {"camera_id": "a", "jpeg_base64": "", "width": 0, "height": 0},
            {"camera_id": "b", "jpeg_base64": "", "width": 0, "height": 0},
            {"camera_id": "c", "jpeg_base64": "", "width": 0, "height": 0},
        ]);
        let app = router(Config {
            max_cameras: 2,
            ..test_config()
        });
        let (status, body) = post_act_on(app, payload).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(String::from_utf8_lossy(&body).contains("too many cameras"));
    }

    #[tokio::test]
    async fn oversized_jpeg_is_rejected() {
        let mut payload = on_time_observation("arm-01", 1);
        payload["cameras"] = json!([{
            "camera_id": "wrist",
            "jpeg_base64": "A".repeat(32),
            "width": 1,
            "height": 1
        }]);
        let app = router(Config {
            max_jpeg_bytes: 8,
            ..test_config()
        });
        let (status, body) = post_act_on(app, payload).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(String::from_utf8_lossy(&body).contains("jpeg too large"));
        assert!(!String::from_utf8_lossy(&body).contains("AAAA"));
    }

    #[tokio::test]
    async fn too_many_joints_are_rejected() {
        let mut payload = on_time_observation("arm-01", 1);
        payload["proprioception"]["joint_positions"] = json!([0.1, 9.87, 0.3]);
        let app = router(Config {
            max_joints: 2,
            ..test_config()
        });
        let (status, body) = post_act_on(app, payload).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(String::from_utf8_lossy(&body).contains("too many joints"));
        assert!(!String::from_utf8_lossy(&body).contains("9.87"));
    }

    #[tokio::test]
    async fn empty_robot_id_is_rejected() {
        let payload = on_time_observation("", 1);
        let (status, body) = post_act_on(router(test_config()), payload).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(String::from_utf8_lossy(&body).contains("robot_id required"));
    }

    #[tokio::test]
    async fn overlong_robot_id_is_rejected() {
        let payload = on_time_observation("arm-OVERFLOW-99", 1);
        let app = router(Config {
            max_robot_id_bytes: 8,
            ..test_config()
        });
        let (status, body) = post_act_on(app, payload).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        assert!(String::from_utf8_lossy(&body).contains("robot_id too long"));
        assert!(!String::from_utf8_lossy(&body).contains("OVERFLOW"));
    }

    #[tokio::test]
    async fn empty_robot_id_does_not_take_a_warmup_slot() {
        let app = router(Config {
            warmup_robots: 1,
            min_samples: 1000,
            batch_window: Duration::from_millis(1),
            ..test_config()
        });
        let (status, _) = post_act_on(app.clone(), on_time_observation("", 1)).await;
        assert_eq!(status, StatusCode::BAD_REQUEST);
        let (status, _) = post_act_on(app, on_time_observation("arm-01", 1)).await;
        assert_eq!(status, StatusCode::OK);
    }

    #[tokio::test]
    async fn non_finite_sidecar_chunk_is_dropped() {
        struct InfPolicy;

        #[async_trait::async_trait]
        impl crate::policy::Policy for InfPolicy {
            async fn infer_batch(
                &self,
                observations: &[crate::protocol::Observation],
                _timeout: Duration,
            ) -> Vec<crate::protocol::ActionChunk> {
                observations
                    .iter()
                    .map(|observation| {
                        let mut chunk = crate::policy::hold_chunk(observation);
                        chunk.steps[0].joint_positions = vec![f32::INFINITY];
                        chunk
                    })
                    .collect()
            }
        }

        let app = router_with_policy(test_config(), Arc::new(InfPolicy));
        let (status, body) = post_act_on(app, on_time_observation("arm-01", 1)).await;
        assert_eq!(status, StatusCode::NO_CONTENT);
        assert!(body.is_empty());
    }
}
