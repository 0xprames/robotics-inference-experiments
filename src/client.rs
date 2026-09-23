use std::time::Duration;

use chrono::Utc;
use reqwest::StatusCode;

use crate::policy::is_stale;
use crate::protocol::{ActionChunk, Observation};
use crate::report::parse_site_http_url;

/// Robot-side follow-through: a chunk, or onboard System 1. Never a second URL.
#[derive(Clone, Debug, PartialEq)]
pub enum Followthrough {
    Chunk(ActionChunk),
    System1,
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

#[cfg(test)]
mod tests {
    use super::{ActClient, Followthrough};
    use crate::config::Config;
    use crate::protocol::{Observation, Proprioception};
    use crate::server::router;
    use chrono::Utc;
    use std::time::Duration;

    fn test_config() -> Config {
        Config {
            batch_window: Duration::from_millis(5),
            max_batch: 8,
            admit_p99: Duration::from_millis(100),
            min_samples: 0,
            warmup_robots: 8,
            queue_depth: 32,
            policy_timeout: Duration::from_millis(200),
            max_cameras: 8,
            max_jpeg_bytes: 512 * 1024,
            robot_idle: Duration::ZERO,
        }
    }

    fn observation(late: bool) -> Observation {
        let now = Utc::now();
        Observation {
            robot_id: "arm-01".into(),
            sequence: 1,
            captured_at: now,
            deadline_at: if late {
                now - chrono::Duration::seconds(1)
            } else {
                now + chrono::Duration::seconds(1)
            },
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
}
