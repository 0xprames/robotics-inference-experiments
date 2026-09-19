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
    current: Sidecar,
    candidate: Option<Sidecar>,
}

#[derive(Clone, Debug)]
struct Sidecar {
    infer_url: Url,
    ready_url: Url,
    expected_digest: Option<String>,
}

impl Sidecar {
    fn parse(raw_url: &str, expected_digest: Option<String>) -> Result<Self, String> {
        let infer_url = parse_loopback_http_url(raw_url)?;
        let mut ready_url = infer_url.clone();
        ready_url.set_path("/readyz");
        ready_url.set_query(None);
        ready_url.set_fragment(None);
        Ok(Self {
            infer_url,
            ready_url,
            expected_digest,
        })
    }

    fn digest_ok(&self, headers: &reqwest::header::HeaderMap) -> bool {
        match &self.expected_digest {
            None => true,
            Some(expected) => {
                headers
                    .get("x-policy-digest")
                    .and_then(|value| value.to_str().ok())
                    == Some(expected.as_str())
            }
        }
    }
}

impl HttpPolicy {
    pub fn new(raw_url: &str) -> Result<Self, String> {
        Self::pinned(raw_url, None)
    }

    pub fn pinned(raw_url: &str, expected_digest: Option<String>) -> Result<Self, String> {
        Self::with_candidate(raw_url, expected_digest, None, None)
    }

    pub fn with_candidate(
        current_url: &str,
        current_digest: Option<String>,
        candidate_url: Option<&str>,
        candidate_digest: Option<String>,
    ) -> Result<Self, String> {
        let client = Client::builder()
            .no_proxy()
            .build()
            .map_err(|error| error.to_string())?;
        let candidate = match candidate_url {
            Some(url) => Some(Sidecar::parse(url, candidate_digest)?),
            None => None,
        };
        Ok(Self {
            client,
            current: Sidecar::parse(current_url, current_digest)?,
            candidate,
        })
    }

    async fn sidecar_ready(&self, sidecar: &Sidecar) -> bool {
        match self
            .client
            .get(sidecar.ready_url.clone())
            .timeout(Duration::from_millis(100))
            .send()
            .await
        {
            Ok(response) => response.status().is_success() && sidecar.digest_ok(response.headers()),
            Err(_) => false,
        }
    }

    async fn infer_on(
        &self,
        sidecar: &Sidecar,
        observations: &[Observation],
        timeout: Duration,
    ) -> Vec<ActionChunk> {
        let response = self
            .client
            .post(sidecar.infer_url.clone())
            .timeout(timeout)
            .json(&InferRequest {
                observations: observations.to_vec(),
            })
            .send()
            .await;
        let parsed = match response {
            Ok(response) => {
                if !sidecar.digest_ok(response.headers()) {
                    warn!("policy digest mismatch; dropping batch");
                    return Vec::new();
                }
                response.error_for_status()
            }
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
        if let Some(candidate) = &self.candidate {
            if self.sidecar_ready(candidate).await {
                let chunks = self.infer_on(candidate, observations, timeout).await;
                if !chunks.is_empty() {
                    return chunks;
                }
                warn!("candidate sidecar failed; rolling back to current");
            }
        }
        if self.sidecar_ready(&self.current).await {
            return self.infer_on(&self.current, observations, timeout).await;
        }
        Vec::new()
    }

    async fn ready(&self) -> bool {
        if let Some(candidate) = &self.candidate {
            if self.sidecar_ready(candidate).await {
                return true;
            }
        }
        self.sidecar_ready(&self.current).await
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
        sidecar_with(None, 9.0).await
    }

    async fn sidecar_with_digest(digest: Option<&'static str>) -> SocketAddr {
        sidecar_with(digest, 9.0).await
    }

    async fn sidecar_with(digest: Option<&'static str>, joint: f32) -> SocketAddr {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        tokio::spawn(async move {
            axum::serve(
                listener,
                Router::new()
                    .route(
                        "/readyz",
                        get(move || async move {
                            let mut headers = axum::http::HeaderMap::new();
                            if let Some(digest) = digest {
                                headers.insert(
                                    "x-policy-digest",
                                    axum::http::HeaderValue::from_static(digest),
                                );
                            }
                            (headers, "ok\n")
                        }),
                    )
                    .route(
                        "/v1/infer",
                        post(move |Json(request): Json<InferRequest>| async move {
                            let chunks = request
                                .observations
                                .iter()
                                .map(|observation| {
                                    let mut chunk = hold_chunk(observation);
                                    chunk.steps[0].joint_positions = vec![joint];
                                    chunk
                                })
                                .collect();
                            let mut headers = axum::http::HeaderMap::new();
                            if let Some(digest) = digest {
                                headers.insert(
                                    "x-policy-digest",
                                    axum::http::HeaderValue::from_static(digest),
                                );
                            }
                            (headers, Json(InferResponse { chunks }))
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

    #[tokio::test]
    async fn matching_digest_is_ready() {
        let addr = sidecar_with_digest(Some("sha256:abc")).await;
        let policy = HttpPolicy::pinned(
            &format!("http://{addr}/v1/infer"),
            Some("sha256:abc".into()),
        )
        .unwrap();
        assert!(policy.ready().await);
        let chunks = policy
            .infer_batch(&[observation()], Duration::from_secs(1))
            .await;
        assert_eq!(chunks[0].steps[0].joint_positions, vec![9.0]);
    }

    #[tokio::test]
    async fn mismatched_digest_fails_closed() {
        let addr = sidecar_with_digest(Some("sha256:abc")).await;
        let policy = HttpPolicy::pinned(
            &format!("http://{addr}/v1/infer"),
            Some("sha256:other".into()),
        )
        .unwrap();
        assert!(!policy.ready().await);
        let chunks = policy
            .infer_batch(&[observation()], Duration::from_secs(1))
            .await;
        assert!(chunks.is_empty());
    }

    #[tokio::test]
    async fn candidate_is_used_when_ready() {
        let current = sidecar_with(Some("sha256:current"), 1.0).await;
        let candidate = sidecar_with(Some("sha256:next"), 9.0).await;
        let policy = HttpPolicy::with_candidate(
            &format!("http://{current}/v1/infer"),
            Some("sha256:current".into()),
            Some(&format!("http://{candidate}/v1/infer")),
            Some("sha256:next".into()),
        )
        .unwrap();
        let chunks = policy
            .infer_batch(&[observation()], Duration::from_secs(1))
            .await;
        assert_eq!(chunks[0].steps[0].joint_positions, vec![9.0]);
    }

    #[tokio::test]
    async fn candidate_not_ready_rolls_back_to_current() {
        let current = sidecar_with(Some("sha256:current"), 1.0).await;
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let candidate = listener.local_addr().unwrap();
        drop(listener);
        let policy = HttpPolicy::with_candidate(
            &format!("http://{current}/v1/infer"),
            Some("sha256:current".into()),
            Some(&format!("http://{candidate}/v1/infer")),
            Some("sha256:next".into()),
        )
        .unwrap();
        assert!(policy.ready().await);
        let chunks = policy
            .infer_batch(&[observation()], Duration::from_secs(1))
            .await;
        assert_eq!(chunks[0].steps[0].joint_positions, vec![1.0]);
    }

    #[tokio::test]
    async fn candidate_digest_mismatch_rolls_back() {
        let current = sidecar_with(Some("sha256:current"), 1.0).await;
        let candidate = sidecar_with(Some("sha256:other"), 9.0).await;
        let policy = HttpPolicy::with_candidate(
            &format!("http://{current}/v1/infer"),
            Some("sha256:current".into()),
            Some(&format!("http://{candidate}/v1/infer")),
            Some("sha256:next".into()),
        )
        .unwrap();
        let chunks = policy
            .infer_batch(&[observation()], Duration::from_secs(1))
            .await;
        assert_eq!(chunks[0].steps[0].joint_positions, vec![1.0]);
    }

    #[tokio::test]
    async fn hashed_artifact_pins_sidecar() {
        let digest = crate::artifact_digest({
            let path =
                std::env::temp_dir().join(format!("robot-inference-engine-{}", std::process::id()));
            std::fs::write(&path, b"vla-weights").unwrap();
            path
        })
        .unwrap();
        let leaked: &'static str = Box::leak(digest.clone().into_boxed_str());
        let addr = sidecar_with(Some(leaked), 9.0).await;
        let policy = HttpPolicy::pinned(&format!("http://{addr}/v1/infer"), Some(digest)).unwrap();
        assert!(policy.ready().await);
        let chunks = policy
            .infer_batch(&[observation()], Duration::from_secs(1))
            .await;
        assert_eq!(chunks[0].steps[0].joint_positions, vec![9.0]);
    }
}
