use std::sync::Mutex;
use std::time::Duration;

use chrono::Utc;
use reqwest::StatusCode;
use tokio_stream::StreamExt;
use tokio_stream::wrappers::ReceiverStream;
use tonic::Request;
use tonic::transport::{Certificate, Channel, ClientTlsConfig, Identity};

use crate::grpc::pb;
use crate::grpc::pb::robot_inference_client::RobotInferenceClient;
use crate::grpc::{action_chunk_from_proto, observation_to_proto};
use crate::policy::is_stale;
use crate::protocol::{ActionChunk, Observation, executed_interval_ms};
use crate::report::parse_site_http_url;

/// Robot-side follow-through: a chunk, or onboard System 1. Never a second URL.
#[derive(Clone, Debug, PartialEq)]
pub enum Followthrough {
    Chunk(ActionChunk),
    System1,
}

impl Followthrough {
    /// Milliseconds of the applied chunk. System 1 is zero so the next beat uses the deadline.
    pub fn executed_ms(&self) -> u32 {
        match self {
            Followthrough::Chunk(chunk) => executed_interval_ms(chunk),
            Followthrough::System1 => 0,
        }
    }
}

/// Put the applied interval on the next observation. System 1 clears it.
pub fn carry_interval(observation: &mut Observation, previous: &Followthrough) {
    observation.last_interval_ms = previous.executed_ms();
}

#[derive(Clone, Debug)]
pub struct ActClient {
    client: reqwest::Client,
    url: url::Url,
}

impl ActClient {
    pub fn new(raw_url: &str, timeout: Duration) -> Result<Self, String> {
        Self::with_tls(raw_url, timeout, None)
    }

    pub fn with_tls(
        raw_url: &str,
        timeout: Duration,
        tls: Option<crate::report::ReportTls>,
    ) -> Result<Self, String> {
        let url = parse_site_http_url(raw_url)?;
        let client = crate::report::site_http_client(url.scheme(), tls.as_ref(), Some(timeout))?;
        Ok(Self { client, url })
    }

    pub fn url(&self) -> &url::Url {
        &self.url
    }

    /// POST one observation. 204, 5xx, timeout, and disconnect are System 1.
    pub async fn followthrough(&self, observation: &Observation) -> Followthrough {
        match self
            .client
            .post(self.url.clone())
            .json(observation)
            .send()
            .await
        {
            Ok(response) if response.status() == StatusCode::OK => {
                match response.json::<ActionChunk>().await {
                    Ok(chunk) if !is_stale(&chunk, Utc::now()) => Followthrough::Chunk(chunk),
                    _ => Followthrough::System1,
                }
            }
            _ => Followthrough::System1,
        }
    }
}

/// Robot-side `Control` stream. Silence, error, stale, and disconnect are System 1.
pub struct ControlClient {
    endpoint: tonic::transport::Endpoint,
    timeout: Duration,
    channel: Mutex<Option<Channel>>,
}

impl ControlClient {
    pub fn new(raw_url: &str, timeout: Duration) -> Result<Self, String> {
        Self::with_tls(raw_url, timeout, None)
    }

    pub fn with_tls(
        raw_url: &str,
        timeout: Duration,
        tls: Option<crate::report::ReportTls>,
    ) -> Result<Self, String> {
        let url = parse_site_http_url(raw_url)?;
        let mut endpoint = Channel::from_shared(url.to_string())
            .map_err(|error| error.to_string())?
            .connect_timeout(timeout)
            .timeout(timeout);
        if url.scheme() == "https" {
            let tls =
                tls.ok_or_else(|| "https requires a site CA, client cert, and key".to_string())?;
            let _ = rustls::crypto::ring::default_provider().install_default();
            let host = url.host_str().unwrap_or("localhost").to_string();
            endpoint = endpoint
                .tls_config(
                    ClientTlsConfig::new()
                        .domain_name(host)
                        .ca_certificate(Certificate::from_pem(&tls.ca_pem))
                        .identity(Identity::from_pem(&tls.cert_pem, &tls.key_pem)),
                )
                .map_err(|error| error.to_string())?;
        } else if tls.is_some() {
            return Err("TLS files require https".into());
        }
        Ok(Self {
            endpoint,
            timeout,
            channel: Mutex::new(None),
        })
    }

    /// One observation on `Control`. Silence, timeout, and disconnect are System 1.
    pub async fn followthrough(&self, observation: &Observation) -> Followthrough {
        match tokio::time::timeout(self.timeout, self.control_once(observation)).await {
            Ok(Followthrough::Chunk(chunk)) if !is_stale(&chunk, Utc::now()) => {
                Followthrough::Chunk(chunk)
            }
            _ => Followthrough::System1,
        }
    }

    /// Open a long-lived `Control` stream. Silence is System 1; the stream stays up.
    pub async fn session(&self) -> Option<ControlSession> {
        let channel = self.channel().await?;
        let mut client = RobotInferenceClient::new(channel);
        let (tx, rx) = tokio::sync::mpsc::channel(8);
        let outbound = client
            .control(Request::new(ReceiverStream::new(rx)))
            .await
            .ok()?
            .into_inner();
        Some(ControlSession {
            tx,
            outbound,
            timeout: self.timeout,
        })
    }

    async fn control_once(&self, observation: &Observation) -> Followthrough {
        let channel = match self.channel().await {
            Some(channel) => channel,
            None => return Followthrough::System1,
        };
        let mut client = RobotInferenceClient::new(channel);
        let request = Request::new(tokio_stream::iter([observation_to_proto(observation)]));
        let mut outbound = match client.control(request).await {
            Ok(response) => response.into_inner(),
            Err(_) => return Followthrough::System1,
        };
        match outbound.next().await {
            Some(Ok(chunk)) => match action_chunk_from_proto(chunk) {
                Some(chunk) if !is_stale(&chunk, Utc::now()) => Followthrough::Chunk(chunk),
                _ => Followthrough::System1,
            },
            _ => Followthrough::System1,
        }
    }

    async fn channel(&self) -> Option<Channel> {
        if let Some(channel) = self.channel.lock().expect("control channel").clone() {
            return Some(channel);
        }
        let channel = self.endpoint.connect().await.ok()?;
        *self.channel.lock().expect("control channel") = Some(channel.clone());
        Some(channel)
    }
}

/// Persistent robot-side `Control` stream. One RPC for many beats.
pub struct ControlSession {
    tx: tokio::sync::mpsc::Sender<pb::Observation>,
    outbound: tonic::Streaming<pb::ActionChunk>,
    timeout: Duration,
}

impl ControlSession {
    /// Send one observation on the open stream. Silence, stale, and disconnect are System 1.
    pub async fn followthrough(&mut self, observation: &Observation) -> Followthrough {
        if self
            .tx
            .send(observation_to_proto(observation))
            .await
            .is_err()
        {
            return Followthrough::System1;
        }
        let wait = wait_budget(self.timeout, observation);
        let deadline = tokio::time::Instant::now() + wait;
        loop {
            match tokio::time::timeout_at(deadline, self.outbound.next()).await {
                Ok(Some(Ok(message))) => match action_chunk_from_proto(message) {
                    Some(chunk) if chunk.in_response_to_sequence < observation.sequence => {
                        continue;
                    }
                    Some(chunk) if chunk.in_response_to_sequence != observation.sequence => {
                        return Followthrough::System1;
                    }
                    Some(chunk) if !is_stale(&chunk, Utc::now()) => {
                        return Followthrough::Chunk(chunk);
                    }
                    _ => return Followthrough::System1,
                },
                _ => return Followthrough::System1,
            }
        }
    }
}

fn wait_budget(timeout: Duration, observation: &Observation) -> Duration {
    match observation
        .deadline_at
        .signed_duration_since(Utc::now())
        .to_std()
    {
        Ok(until) if !until.is_zero() => {
            timeout.min(until.saturating_add(Duration::from_millis(25)))
        }
        _ => timeout.min(Duration::from_millis(50)),
    }
}

#[cfg(test)]
mod tests {
    use super::{ActClient, ControlClient, Followthrough, carry_interval};
    use crate::app::App;
    use crate::config::Config;
    use crate::policy::HoldPolicy;
    use crate::protocol::{Observation, Proprioception};
    use crate::server::router;
    use chrono::Utc;
    use std::net::SocketAddr;
    use std::sync::Arc;
    use std::time::Duration;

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

    fn observation(late: bool) -> Observation {
        beat(1, late)
    }

    fn beat(sequence: u64, late: bool) -> Observation {
        let now = Utc::now();
        Observation {
            robot_id: "arm-01".into(),
            sequence,
            captured_at: now,
            deadline_at: if late {
                now - chrono::Duration::seconds(1)
            } else {
                now + chrono::Duration::seconds(1)
            },
            last_interval_ms: 0,
            cameras: Vec::new(),
            proprioception: Proprioception {
                joint_positions: vec![0.2],
                ..Proprioception::default()
            },
        }
    }

    async fn serve() -> String {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(listener, router(test_config())).await.unwrap();
        });
        format!("http://{addr}/v1/act")
    }

    #[test]
    fn client_rejects_cloud_act_url() {
        assert!(ActClient::new("http://api.openai.com/v1/act", Duration::from_millis(50)).is_err());
    }

    #[tokio::test]
    async fn on_time_follows_chunk() {
        let url = serve().await;
        let client = ActClient::new(&url, Duration::from_secs(1)).unwrap();
        match client.followthrough(&observation(false)).await {
            Followthrough::Chunk(chunk) => {
                assert_eq!(chunk.in_response_to_sequence, 1);
                assert_eq!(chunk.steps[0].joint_positions[0], 0.2);
            }
            Followthrough::System1 => panic!("expected chunk"),
        }
    }

    #[tokio::test]
    async fn late_is_system1() {
        let url = serve().await;
        let client = ActClient::new(&url, Duration::from_secs(1)).unwrap();
        assert_eq!(
            client.followthrough(&observation(true)).await,
            Followthrough::System1
        );
    }

    #[tokio::test]
    async fn dead_link_is_system1() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        drop(listener);
        let client =
            ActClient::new(&format!("http://{addr}/v1/act"), Duration::from_millis(80)).unwrap();
        assert_eq!(
            client.followthrough(&observation(false)).await,
            Followthrough::System1
        );
    }

    #[tokio::test]
    async fn stale_chunk_is_system1() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(
                listener,
                axum::Router::new().route(
                    "/v1/act",
                    axum::routing::post(|| async {
                        let now = Utc::now();
                        axum::Json(crate::protocol::ActionChunk {
                            robot_id: "arm-01".into(),
                            in_response_to_sequence: 1,
                            valid_until: now - chrono::Duration::seconds(1),
                            steps: vec![crate::protocol::ActionStep {
                                joint_positions: vec![9.0],
                                duration_ms: 50,
                            }],
                        })
                    }),
                ),
            )
            .await
            .unwrap();
        });
        let client =
            ActClient::new(&format!("http://{addr}/v1/act"), Duration::from_secs(1)).unwrap();
        assert_eq!(
            client.followthrough(&observation(false)).await,
            Followthrough::System1
        );
    }

    #[test]
    fn https_act_without_mtls_fails_closed() {
        assert!(
            ActClient::new("https://127.0.0.1:8080/v1/act", Duration::from_millis(50)).is_err()
        );
    }

    #[tokio::test]
    async fn mtls_act_follows_chunk() {
        let (server_tls, client_tls) = crate::tls::mint_site_certs();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            crate::server::serve_http(
                listener,
                router(test_config()),
                std::future::pending(),
                Some(server_tls),
            )
            .await
            .unwrap();
        });
        let client = ActClient::with_tls(
            &format!("https://localhost:{}/v1/act", addr.port()),
            Duration::from_secs(1),
            Some(client_tls),
        )
        .unwrap();
        match client.followthrough(&observation(false)).await {
            Followthrough::Chunk(chunk) => {
                assert_eq!(chunk.in_response_to_sequence, 1);
                assert_eq!(chunk.steps[0].joint_positions[0], 0.2);
            }
            Followthrough::System1 => panic!("expected chunk"),
        }
    }

    #[tokio::test]
    async fn plaintext_to_mtls_is_system1() {
        let (server_tls, _) = crate::tls::mint_site_certs();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            crate::server::serve_http(
                listener,
                router(test_config()),
                std::future::pending(),
                Some(server_tls),
            )
            .await
            .unwrap();
        });
        let client =
            ActClient::new(&format!("http://{addr}/v1/act"), Duration::from_millis(80)).unwrap();
        assert_eq!(
            client.followthrough(&observation(false)).await,
            Followthrough::System1
        );
    }

    async fn serve_control(tls: Option<crate::report::ReportTls>) -> SocketAddr {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        drop(listener);
        let app = App::new(test_config(), Arc::new(HoldPolicy::default()));
        tokio::spawn(async move {
            crate::grpc::serve_grpc(addr, app, std::future::pending(), tls)
                .await
                .unwrap();
        });
        tokio::time::sleep(Duration::from_millis(30)).await;
        addr
    }

    #[test]
    fn control_rejects_cloud_url() {
        assert!(
            ControlClient::new("http://api.openai.com:443", Duration::from_millis(50)).is_err()
        );
    }

    #[test]
    fn https_control_without_mtls_fails_closed() {
        assert!(ControlClient::new("https://127.0.0.1:50051", Duration::from_millis(50)).is_err());
    }

    #[tokio::test]
    async fn on_time_control_follows_chunk() {
        let addr = serve_control(None).await;
        let client = ControlClient::new(&format!("http://{addr}"), Duration::from_secs(1)).unwrap();
        match client.followthrough(&observation(false)).await {
            Followthrough::Chunk(chunk) => {
                assert_eq!(chunk.in_response_to_sequence, 1);
                assert_eq!(chunk.steps[0].joint_positions[0], 0.2);
            }
            Followthrough::System1 => panic!("expected chunk"),
        }
    }

    #[tokio::test]
    async fn late_control_is_system1() {
        let addr = serve_control(None).await;
        let client = ControlClient::new(&format!("http://{addr}"), Duration::from_secs(1)).unwrap();
        assert_eq!(
            client.followthrough(&observation(true)).await,
            Followthrough::System1
        );
    }

    #[tokio::test]
    async fn dead_control_is_system1() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        drop(listener);
        let client =
            ControlClient::new(&format!("http://{addr}"), Duration::from_millis(80)).unwrap();
        assert_eq!(
            client.followthrough(&observation(false)).await,
            Followthrough::System1
        );
    }

    #[tokio::test]
    async fn mtls_control_follows_chunk() {
        let (server_tls, client_tls) = crate::tls::mint_site_certs();
        let addr = serve_control(Some(server_tls)).await;
        let client = ControlClient::with_tls(
            &format!("https://localhost:{}", addr.port()),
            Duration::from_secs(1),
            Some(client_tls),
        )
        .unwrap();
        match client.followthrough(&observation(false)).await {
            Followthrough::Chunk(chunk) => {
                assert_eq!(chunk.in_response_to_sequence, 1);
                assert_eq!(chunk.steps[0].joint_positions[0], 0.2);
            }
            Followthrough::System1 => panic!("expected chunk"),
        }
    }

    #[tokio::test]
    async fn plaintext_control_to_mtls_is_system1() {
        let (server_tls, _) = crate::tls::mint_site_certs();
        let addr = serve_control(Some(server_tls)).await;
        let client =
            ControlClient::new(&format!("http://{addr}"), Duration::from_millis(80)).unwrap();
        assert_eq!(
            client.followthrough(&observation(false)).await,
            Followthrough::System1
        );
    }

    #[tokio::test]
    async fn control_session_keeps_the_stream() {
        let addr = serve_control(None).await;
        let client =
            ControlClient::new(&format!("http://{addr}"), Duration::from_millis(200)).unwrap();
        let mut session = client.session().await.expect("session");
        match session.followthrough(&beat(1, false)).await {
            Followthrough::Chunk(chunk) => {
                assert_eq!(chunk.in_response_to_sequence, 1);
            }
            Followthrough::System1 => panic!("expected chunk"),
        }
        assert_eq!(
            session.followthrough(&beat(2, true)).await,
            Followthrough::System1
        );
        match session.followthrough(&beat(3, false)).await {
            Followthrough::Chunk(chunk) => {
                assert_eq!(chunk.in_response_to_sequence, 3);
            }
            Followthrough::System1 => panic!("stream must survive silence"),
        }
    }

    #[tokio::test]
    async fn control_session_carries_the_applied_interval() {
        let addr = serve_control(None).await;
        let client =
            ControlClient::new(&format!("http://{addr}"), Duration::from_millis(200)).unwrap();
        let mut session = client.session().await.expect("session");
        let first = session.followthrough(&beat(1, false)).await;
        assert_eq!(first.executed_ms(), 50);
        let mut next = beat(2, false);
        carry_interval(&mut next, &first);
        assert_eq!(next.last_interval_ms, 50);
        let silence = session.followthrough(&beat(2, true)).await;
        carry_interval(&mut next, &silence);
        assert_eq!(next.last_interval_ms, 0);
    }

    #[tokio::test]
    async fn control_session_drops_rewound_sequence() {
        let addr = serve_control(None).await;
        let client =
            ControlClient::new(&format!("http://{addr}"), Duration::from_millis(200)).unwrap();
        let mut session = client.session().await.expect("session");
        match session.followthrough(&beat(2, false)).await {
            Followthrough::Chunk(chunk) => assert_eq!(chunk.in_response_to_sequence, 2),
            Followthrough::System1 => panic!("expected chunk"),
        }
        assert_eq!(
            session.followthrough(&beat(1, false)).await,
            Followthrough::System1
        );
        match session.followthrough(&beat(3, false)).await {
            Followthrough::Chunk(chunk) => assert_eq!(chunk.in_response_to_sequence, 3),
            Followthrough::System1 => panic!("stream must survive rewind"),
        }
    }
}
