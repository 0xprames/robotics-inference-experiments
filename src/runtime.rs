use std::time::Duration;

use async_trait::async_trait;
use reqwest::Client;
use tracing::warn;
use url::{Host, Url};

use crate::policy::Policy;
use crate::protocol::{ActionChunk, InferRequest, InferResponse, Observation};

/// Loopback HTTP sidecar. Public hosts are rejected so this cannot become a cloud failover.
#[derive(Clone, Debug)]
pub struct HttpPolicy {
    client: Client,
    infer_url: Url,
    ready_url: Url,
}

impl HttpPolicy {
    pub fn new(raw_url: &str) -> Result<Self, String> {
        let infer_url = parse_loopback_http_url(raw_url)?;
        let mut ready_url = infer_url.clone();
        ready_url.set_path("/readyz");
        ready_url.set_query(None);
        ready_url.set_fragment(None);
        let client = Client::builder()
            .no_proxy()
            .build()
            .map_err(|error| error.to_string())?;
        Ok(Self {
            client,
            infer_url,
            ready_url,
        })
    }
}

#[async_trait]
impl Policy for HttpPolicy {
    async fn infer_batch(
        &self,
        observations: &[Observation],
        timeout: Duration,
    ) -> Vec<ActionChunk> {
        if observations.is_empty() || timeout.is_zero() {
            return Vec::new();
        }
        let response = self
            .client
            .post(self.infer_url.clone())
            .timeout(timeout)
            .json(&InferRequest {
                observations: observations.to_vec(),
            })
            .send()
            .await;
        let parsed = match response {
            Ok(response) => response.error_for_status(),
            Err(error) => Err(error),
        };
        match parsed {
            Ok(response) => match response.json::<InferResponse>().await {
                Ok(body) => body.chunks,
                Err(error) => {
                    warn!(error = %error, "policy sidecar failed; dropping batch");
                    Vec::new()
                }
            },
            Err(error) => {
                warn!(error = %error, "policy sidecar failed; dropping batch");
                Vec::new()
            }
        }
    }

    async fn ready(&self) -> bool {
        self.client
            .get(self.ready_url.clone())
            .timeout(Duration::from_millis(100))
            .send()
            .await
            .map(|response| response.status().is_success())
            .unwrap_or(false)
    }
}

/// Only `http://127.0.0.1`, `http://localhost`, and `http://[::1]` are accepted.
pub fn parse_loopback_http_url(raw: &str) -> Result<Url, String> {
    let url = Url::parse(raw).map_err(|error| error.to_string())?;
    if url.scheme() != "http" {
        return Err("policy URL must be http on loopback".into());
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err("policy URL must not include credentials".into());
    }
    match url.host() {
        Some(Host::Domain("localhost")) => Ok(url),
        Some(Host::Ipv4(ip)) if ip.is_loopback() => Ok(url),
        Some(Host::Ipv6(ip)) if ip.is_loopback() => Ok(url),
        Some(Host::Ipv4(_)) | Some(Host::Ipv6(_)) => {
            Err("policy URL must be loopback, not a routable address".into())
        }
        _ => Err("policy URL must be loopback, not a hostname or cloud endpoint".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::{HttpPolicy, parse_loopback_http_url};
    use crate::policy::{Policy, hold_chunk};
    use crate::protocol::{InferRequest, InferResponse, Observation, Proprioception};
    use axum::{
        Json, Router,
        routing::{get, post},
    };
    use chrono::Utc;
    use std::net::SocketAddr;
    use std::time::Duration;

    #[test]
    fn accepts_loopback() {
        assert!(parse_loopback_http_url("http://127.0.0.1:9000/v1/infer").is_ok());
        assert!(parse_loopback_http_url("http://localhost:9000/v1/infer").is_ok());
        assert!(parse_loopback_http_url("http://[::1]:9000/v1/infer").is_ok());
    }

    #[test]
    fn rejects_cloud_and_lan() {
        for raw in [
            "https://hosted-policy.example/v1/infer",
            "http://api.openai.com/v1/infer",
            "http://8.8.8.8/v1/infer",
            "http://10.0.0.5:9000/v1/infer",
            "http://user:pass@127.0.0.1/v1/infer",
        ] {
            assert!(parse_loopback_http_url(raw).is_err(), "{raw}");
        }
    }

    fn observation() -> Observation {
        let now = Utc::now();
        Observation {
            robot_id: "arm-01".into(),
            sequence: 3,
            captured_at: now,
            deadline_at: now + chrono::Duration::seconds(1),
            cameras: Vec::new(),
            proprioception: Proprioception {
                joint_positions: vec![0.2],
                ..Proprioception::default()
            },
        }
    }

    async fn sidecar_addr() -> SocketAddr {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(
                listener,
                Router::new()
                    .route("/readyz", get(|| async { "ok\n" }))
                    .route(
                        "/v1/infer",
                        post(|Json(request): Json<InferRequest>| async move {
                            let chunks = request
                                .observations
                                .iter()
                                .map(|observation| {
                                    let mut chunk = hold_chunk(observation);
                                    chunk.steps[0].joint_positions = vec![9.0];
                                    chunk
                                })
                                .collect();
                            Json(InferResponse { chunks })
                        }),
                    ),
            )
            .await
            .unwrap();
        });
        addr
    }

    #[tokio::test]
    async fn sidecar_returns_chunks() {
        let addr = sidecar_addr().await;
        let policy = HttpPolicy::new(&format!("http://{addr}/v1/infer")).unwrap();
        let observations = vec![observation()];
        let chunks = policy
            .infer_batch(&observations, Duration::from_secs(1))
            .await;
        assert_eq!(chunks[0].steps[0].joint_positions, vec![9.0]);
        assert!(policy.ready().await);
    }

    #[tokio::test]
    async fn down_sidecar_is_not_ready_and_drops() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        drop(listener);
        let policy = HttpPolicy::new(&format!("http://{addr}/v1/infer")).unwrap();
        let observations = vec![observation()];
        assert!(!policy.ready().await);
        let chunks = policy
            .infer_batch(&observations, Duration::from_millis(50))
            .await;
        assert!(chunks.is_empty());
    }
}
