use std::net::SocketAddr;

use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use chrono::{DateTime, Utc};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tonic::{Request, Response, Status, Streaming};
use tracing::info;

use crate::admission::Decision;
use crate::app::App;
use crate::batcher::{ActOutcome, SubmitError};
use crate::policy::fail_closed;
use crate::protocol::{
    ActionChunk, ActionStep, CameraFrame, Observation, Proprioception, check_frames, check_joints,
    check_robot_id,
};

pub mod pb {
    tonic::include_proto!("cerebral.robot_inference.v1");
}

use pb::robot_inference_server::{RobotInference, RobotInferenceServer};

#[derive(Clone)]
pub struct ControlService {
    app: App,
}

impl ControlService {
    pub fn new(app: App) -> Self {
        Self { app }
    }
}

pub fn service(app: App) -> RobotInferenceServer<ControlService> {
    RobotInferenceServer::new(ControlService::new(app))
}

pub async fn serve_grpc(
    addr: SocketAddr,
    app: App,
    shutdown: impl std::future::Future<Output = ()> + Send + 'static,
    tls: Option<crate::report::ReportTls>,
) -> Result<(), tonic::transport::Error> {
    let mut builder = tonic::transport::Server::builder();
    if let Some(tls) = tls {
        builder = builder.tls_config(crate::tls::grpc_identity(&tls))?;
    }
    builder
        .add_service(service(app))
        .serve_with_shutdown(addr, shutdown)
        .await
}

#[tonic::async_trait]
impl RobotInference for ControlService {
    type ControlStream = ReceiverStream<Result<pb::ActionChunk, Status>>;

    async fn control(
        &self,
        request: Request<Streaming<pb::Observation>>,
    ) -> Result<Response<Self::ControlStream>, Status> {
        let mut inbound = request.into_inner();
        let app = self.app.clone();
        let (tx, rx) = mpsc::channel(32);
        tokio::spawn(async move {
            loop {
                let message = match inbound.message().await {
                    Ok(Some(message)) => message,
                    Ok(None) => break,
                    Err(status) => {
                        let _ = tx.send(Err(status)).await;
                        break;
                    }
                };
                let observation = match observation_from_proto(message) {
                    Ok(observation) => observation,
                    Err(_) => continue,
                };
                if check_robot_id(&observation.robot_id, app.config.max_robot_id_bytes()).is_err() {
                    continue;
                }
                if check_frames(
                    &observation,
                    app.config.max_cameras,
                    app.config.max_jpeg_bytes,
                )
                .is_err()
                {
                    continue;
                }
                if check_joints(&observation, app.config.max_joints()).is_err() {
                    continue;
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
                    continue;
                }
                if app.admission.check(&observation.robot_id) == Decision::Deny {
                    info!(
                        robot_id = %observation.robot_id,
                        admitted = app.admission.admitted(),
                        "refused robot; p99 over budget"
                    );
                    app.metrics.record_admit_denied();
                    continue;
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
                    continue;
                }
                match app.batcher.submit(observation).await {
                    Ok(ActOutcome::Chunk(chunk)) => {
                        if tx.send(Ok(action_chunk_to_proto(&chunk))).await.is_err() {
                            break;
                        }
                    }
                    Ok(ActOutcome::Late { .. }) => {}
                    Err(SubmitError::Backpressure) | Err(SubmitError::Canceled) => {
                        app.metrics.record_backpressure();
                    }
                }
            }
        });
        Ok(Response::new(ReceiverStream::new(rx)))
    }
}

fn observation_from_proto(value: pb::Observation) -> Result<Observation, Status> {
    Ok(Observation {
        robot_id: value.robot_id,
        sequence: value.sequence,
        captured_at: timestamp_to_utc(value.captured_at)?,
        deadline_at: timestamp_to_utc(value.deadline_at)?,
        last_interval_ms: value.last_interval_ms,
        cameras: value.cameras.into_iter().map(camera_from_proto).collect(),
        proprioception: value
            .proprioception
            .map(proprioception_from_proto)
            .unwrap_or_default(),
    })
}

fn camera_from_proto(frame: pb::CameraFrame) -> CameraFrame {
    CameraFrame {
        camera_id: frame.camera_id,
        jpeg_base64: STANDARD.encode(frame.jpeg),
        width: frame.width,
        height: frame.height,
    }
}

fn proprioception_from_proto(value: pb::Proprioception) -> Proprioception {
    Proprioception {
        joint_positions: value.joint_positions,
        joint_velocities: value.joint_velocities,
        end_effector_pose: value.end_effector_pose,
    }
}

fn action_chunk_to_proto(chunk: &ActionChunk) -> pb::ActionChunk {
    pb::ActionChunk {
        robot_id: chunk.robot_id.clone(),
        in_response_to_sequence: chunk.in_response_to_sequence,
        valid_until: Some(utc_to_timestamp(chunk.valid_until)),
        steps: chunk
            .steps
            .iter()
            .map(|step: &ActionStep| pb::ActionStep {
                joint_positions: step.joint_positions.clone(),
                duration_ms: step.duration_ms,
            })
            .collect(),
    }
}

fn timestamp_to_utc(value: Option<prost_types::Timestamp>) -> Result<DateTime<Utc>, Status> {
    let value = value.ok_or_else(|| Status::invalid_argument("timestamp required"))?;
    DateTime::from_timestamp(value.seconds, value.nanos.unsigned_abs())
        .ok_or_else(|| Status::invalid_argument("invalid timestamp"))
}

fn utc_to_timestamp(value: DateTime<Utc>) -> prost_types::Timestamp {
    prost_types::Timestamp {
        seconds: value.timestamp(),
        nanos: value.timestamp_subsec_nanos() as i32,
    }
}

pub(crate) fn observation_to_proto(value: &Observation) -> pb::Observation {
    pb::Observation {
        robot_id: value.robot_id.clone(),
        sequence: value.sequence,
        captured_at: Some(utc_to_timestamp(value.captured_at)),
        deadline_at: Some(utc_to_timestamp(value.deadline_at)),
        last_interval_ms: value.last_interval_ms,
        cameras: value
            .cameras
            .iter()
            .map(|frame| pb::CameraFrame {
                camera_id: frame.camera_id.clone(),
                jpeg: STANDARD
                    .decode(frame.jpeg_base64.as_bytes())
                    .unwrap_or_default(),
                width: frame.width,
                height: frame.height,
            })
            .collect(),
        proprioception: Some(pb::Proprioception {
            joint_positions: value.proprioception.joint_positions.clone(),
            joint_velocities: value.proprioception.joint_velocities.clone(),
            end_effector_pose: value.proprioception.end_effector_pose.clone(),
        }),
    }
}

pub(crate) fn action_chunk_from_proto(value: pb::ActionChunk) -> Option<ActionChunk> {
    Some(ActionChunk {
        robot_id: value.robot_id,
        in_response_to_sequence: value.in_response_to_sequence,
        valid_until: timestamp_to_utc(value.valid_until).ok()?,
        steps: value
            .steps
            .into_iter()
            .map(|step| ActionStep {
                joint_positions: step.joint_positions,
                duration_ms: step.duration_ms,
            })
            .collect(),
    })
}

#[cfg(test)]
mod tests {
    use std::net::SocketAddr;
    use std::sync::Arc;
    use std::time::Duration;

    use chrono::Utc;
    use tokio_stream::StreamExt;
    use tonic::Request;
    use tonic::transport::Channel;

    use super::pb::robot_inference_client::RobotInferenceClient;
    use super::pb::{CameraFrame, Observation, Proprioception};
    use super::{serve_grpc, service};
    use crate::app::App;
    use crate::config::Config;
    use crate::policy::HoldPolicy;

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

    fn proto_observation(robot_id: &str, sequence: u64, late: bool) -> Observation {
        let now = Utc::now();
        let captured = prost_types::Timestamp {
            seconds: now.timestamp(),
            nanos: now.timestamp_subsec_nanos() as i32,
        };
        let deadline = if late {
            now - chrono::Duration::seconds(1)
        } else {
            now + chrono::Duration::seconds(1)
        };
        Observation {
            robot_id: robot_id.into(),
            sequence,
            captured_at: Some(captured),
            deadline_at: Some(prost_types::Timestamp {
                seconds: deadline.timestamp(),
                nanos: deadline.timestamp_subsec_nanos() as i32,
            }),
            last_interval_ms: 0,
            cameras: Vec::new(),
            proprioception: Some(Proprioception {
                joint_positions: vec![0.2],
                joint_velocities: Vec::new(),
                end_effector_pose: Vec::new(),
            }),
        }
    }

    async fn start_server() -> (SocketAddr, App) {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        drop(listener);
        let app = App::new(test_config(), Arc::new(HoldPolicy::default()));
        let serving = app.clone();
        tokio::spawn(async move {
            serve_grpc(addr, serving, std::future::pending(), None)
                .await
                .unwrap();
        });
        tokio::time::sleep(Duration::from_millis(30)).await;
        (addr, app)
    }

    async fn client(addr: SocketAddr) -> RobotInferenceClient<Channel> {
        RobotInferenceClient::connect(format!("http://{addr}"))
            .await
            .unwrap()
    }

    #[tokio::test]
    async fn on_time_stream_returns_chunk() {
        let (addr, _) = start_server().await;
        let mut client = client(addr).await;
        let request = Request::new(tokio_stream::iter([proto_observation("arm-01", 3, false)]));
        let mut outbound = client.control(request).await.unwrap().into_inner();
        let chunk = outbound.next().await.unwrap().unwrap();
        assert_eq!(chunk.in_response_to_sequence, 3);
        assert_eq!(chunk.steps[0].joint_positions[0], 0.2);
        assert!(outbound.next().await.is_none());
    }

    #[tokio::test]
    async fn sequence_jump_stream_is_silent() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        drop(listener);
        let app = App::new(
            Config {
                max_sequence_jump: 8,
                ..test_config()
            },
            Arc::new(HoldPolicy::default()),
        );
        let serving = app.clone();
        tokio::spawn(async move {
            serve_grpc(addr, serving, std::future::pending(), None)
                .await
                .unwrap();
        });
        tokio::time::sleep(Duration::from_millis(30)).await;
        let mut client = client(addr).await;
        let request = Request::new(tokio_stream::iter([
            proto_observation("arm-01", 2, false),
            proto_observation("arm-01", 11, false),
        ]));
        let mut outbound = client.control(request).await.unwrap().into_inner();
        let chunk = outbound.next().await.unwrap().unwrap();
        assert_eq!(chunk.in_response_to_sequence, 2);
        assert!(outbound.next().await.is_none());
    }

    #[tokio::test]
    async fn late_stream_is_silent() {
        let (addr, _) = start_server().await;
        let mut client = client(addr).await;
        let request = Request::new(tokio_stream::iter([proto_observation("arm-01", 4, true)]));
        let mut outbound = client.control(request).await.unwrap().into_inner();
        assert!(outbound.next().await.is_none());
    }

    #[tokio::test]
    async fn future_captured_stream_is_silent() {
        let (addr, _) = start_server().await;
        let mut client = client(addr).await;
        let now = Utc::now();
        let captured = now + chrono::Duration::seconds(2);
        let deadline = now + chrono::Duration::seconds(5);
        let mut observation = proto_observation("arm-01", 4, false);
        observation.captured_at = Some(prost_types::Timestamp {
            seconds: captured.timestamp(),
            nanos: captured.timestamp_subsec_nanos() as i32,
        });
        observation.deadline_at = Some(prost_types::Timestamp {
            seconds: deadline.timestamp(),
            nanos: deadline.timestamp_subsec_nanos() as i32,
        });
        let request = Request::new(tokio_stream::iter([observation]));
        let mut outbound = client.control(request).await.unwrap().into_inner();
        assert!(outbound.next().await.is_none());
    }

    #[tokio::test]
    async fn old_captured_stream_is_silent() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        drop(listener);
        let app = App::new(
            Config {
                max_age: Duration::from_millis(20),
                ..test_config()
            },
            Arc::new(HoldPolicy::default()),
        );
        let serving = app.clone();
        tokio::spawn(async move {
            serve_grpc(addr, serving, std::future::pending(), None)
                .await
                .unwrap();
        });
        tokio::time::sleep(Duration::from_millis(30)).await;
        let mut client = client(addr).await;
        let now = Utc::now();
        let captured = now - chrono::Duration::milliseconds(80);
        let deadline = now + chrono::Duration::seconds(1);
        let mut observation = proto_observation("arm-01", 4, false);
        observation.captured_at = Some(prost_types::Timestamp {
            seconds: captured.timestamp(),
            nanos: captured.timestamp_subsec_nanos() as i32,
        });
        observation.deadline_at = Some(prost_types::Timestamp {
            seconds: deadline.timestamp(),
            nanos: deadline.timestamp_subsec_nanos() as i32,
        });
        let request = Request::new(tokio_stream::iter([observation]));
        let mut outbound = client.control(request).await.unwrap().into_inner();
        assert!(outbound.next().await.is_none());
    }

    #[tokio::test]
    async fn far_deadline_stream_is_silent() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        drop(listener);
        let app = App::new(
            Config {
                max_horizon: Duration::from_millis(250),
                ..test_config()
            },
            Arc::new(HoldPolicy::default()),
        );
        let serving = app.clone();
        tokio::spawn(async move {
            serve_grpc(addr, serving, std::future::pending(), None)
                .await
                .unwrap();
        });
        tokio::time::sleep(Duration::from_millis(30)).await;
        let mut client = client(addr).await;
        let request = Request::new(tokio_stream::iter([proto_observation("arm-01", 4, false)]));
        let mut outbound = client.control(request).await.unwrap().into_inner();
        assert!(outbound.next().await.is_none());
    }

    #[tokio::test]
    async fn oversized_jpeg_stream_is_silent() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        drop(listener);
        let app = App::new(
            Config {
                max_jpeg_bytes: 8,
                ..test_config()
            },
            Arc::new(HoldPolicy::default()),
        );
        let serving = app.clone();
        tokio::spawn(async move {
            serve_grpc(addr, serving, std::future::pending(), None)
                .await
                .unwrap();
        });
        tokio::time::sleep(Duration::from_millis(30)).await;
        let mut client = client(addr).await;
        let mut observation = proto_observation("arm-01", 3, false);
        observation.cameras = vec![CameraFrame {
            camera_id: "wrist".into(),
            jpeg: vec![0; 64],
            width: 1,
            height: 1,
        }];
        let request = Request::new(tokio_stream::iter([observation]));
        let mut outbound = client.control(request).await.unwrap().into_inner();
        assert!(outbound.next().await.is_none());
    }

    #[tokio::test]
    async fn too_many_joints_stream_is_silent() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        drop(listener);
        let app = App::new(
            Config {
                max_joints: 2,
                ..test_config()
            },
            Arc::new(HoldPolicy::default()),
        );
        let serving = app.clone();
        tokio::spawn(async move {
            serve_grpc(addr, serving, std::future::pending(), None)
                .await
                .unwrap();
        });
        tokio::time::sleep(Duration::from_millis(30)).await;
        let mut client = client(addr).await;
        let mut observation = proto_observation("arm-01", 3, false);
        observation.proprioception = Some(Proprioception {
            joint_positions: vec![0.1, 0.2, 0.3],
            joint_velocities: Vec::new(),
            end_effector_pose: Vec::new(),
        });
        let request = Request::new(tokio_stream::iter([observation]));
        let mut outbound = client.control(request).await.unwrap().into_inner();
        assert!(outbound.next().await.is_none());
    }

    #[tokio::test]
    async fn empty_robot_id_stream_is_silent() {
        let (addr, _) = start_server().await;
        let mut client = client(addr).await;
        let request = Request::new(tokio_stream::iter([proto_observation("", 3, false)]));
        let mut outbound = client.control(request).await.unwrap().into_inner();
        assert!(outbound.next().await.is_none());
    }

    #[tokio::test]
    async fn overlong_robot_id_stream_is_silent() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        drop(listener);
        let app = App::new(
            Config {
                max_robot_id_bytes: 8,
                ..test_config()
            },
            Arc::new(HoldPolicy::default()),
        );
        let serving = app.clone();
        tokio::spawn(async move {
            serve_grpc(addr, serving, std::future::pending(), None)
                .await
                .unwrap();
        });
        tokio::time::sleep(Duration::from_millis(30)).await;
        let mut client = client(addr).await;
        let request = Request::new(tokio_stream::iter([proto_observation(
            "arm-OVERFLOW-99",
            3,
            false,
        )]));
        let mut outbound = client.control(request).await.unwrap().into_inner();
        assert!(outbound.next().await.is_none());
    }

    #[tokio::test]
    async fn non_finite_joints_stream_is_silent() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        drop(listener);
        let app = App::new(test_config(), Arc::new(HoldPolicy::default()));
        let serving = app.clone();
        tokio::spawn(async move {
            serve_grpc(addr, serving, std::future::pending(), None)
                .await
                .unwrap();
        });
        tokio::time::sleep(Duration::from_millis(30)).await;
        let mut client = client(addr).await;
        let mut observation = proto_observation("arm-01", 3, false);
        observation.proprioception = Some(Proprioception {
            joint_positions: vec![f32::NAN],
            joint_velocities: Vec::new(),
            end_effector_pose: Vec::new(),
        });
        let request = Request::new(tokio_stream::iter([observation]));
        let mut outbound = client.control(request).await.unwrap().into_inner();
        assert!(outbound.next().await.is_none());
    }

    #[tokio::test]
    async fn full_queue_stream_stays_silent() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        drop(listener);
        let entered = Arc::new(tokio::sync::Notify::new());
        let hold = Arc::new(tokio::sync::Mutex::new(()));
        let guard = hold.lock().await;
        let app = App::new(
            Config {
                queue_depth: 1,
                batch_window: Duration::from_millis(1),
                ..test_config()
            },
            Arc::new(crate::policy::GatePolicy {
                entered: Arc::clone(&entered),
                hold: Arc::clone(&hold),
            }),
        );
        let serving = app.clone();
        tokio::spawn(async move {
            serve_grpc(addr, serving, std::future::pending(), None)
                .await
                .unwrap();
        });
        tokio::time::sleep(Duration::from_millis(30)).await;

        let mut first = client(addr).await;
        let first_task = tokio::spawn(async move {
            let request = Request::new(tokio_stream::iter([proto_observation("arm-01", 1, false)]));
            let mut outbound = first.control(request).await.unwrap().into_inner();
            outbound.next().await
        });
        entered.notified().await;

        let extras: Vec<_> = (2..=6)
            .map(|i| {
                tokio::spawn(async move {
                    let mut client = client(addr).await;
                    let request = Request::new(tokio_stream::iter([proto_observation(
                        &format!("arm-{i:02}"),
                        1,
                        false,
                    )]));
                    let mut outbound = client.control(request).await.unwrap().into_inner();
                    outbound.next().await
                })
            })
            .collect();
        let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
        loop {
            if app.metrics.snapshot().backpressure >= 1 {
                break;
            }
            if tokio::time::Instant::now() > deadline {
                panic!("queue never overflowed");
            }
            tokio::time::sleep(Duration::from_millis(5)).await;
        }
        drop(guard);

        let first_chunk = first_task.await.unwrap().unwrap();
        assert!(first_chunk.is_ok());
        let mut silent = 0;
        for extra in extras {
            match extra.await.unwrap() {
                None => silent += 1,
                Some(Ok(_)) => {}
                Some(Err(status)) => panic!("Control stream must not error: {status}"),
            }
        }
        assert!(silent >= 1);
    }

    #[tokio::test]
    async fn service_builds() {
        let app = App::new(test_config(), Arc::new(HoldPolicy::default()));
        let _ = service(app);
    }
}
