use std::path::{Path, PathBuf};
use std::time::Duration;

use async_trait::async_trait;
use http_body_util::{BodyExt, Full};
use hyper::body::Bytes;
use reqwest::Client;
use tracing::warn;
use url::{Host, Url};

use crate::policy::Policy;
use crate::protocol::{ActionChunk, InferRequest, InferResponse, Observation};

/// Loopback HTTP or Unix-socket sidecar. Public hosts are rejected.
#[derive(Clone, Debug)]
pub struct HttpPolicy {
    client: Client,
    current: Sidecar,
    candidate: Option<Sidecar>,
}

#[derive(Clone, Debug)]
struct Sidecar {
    target: SidecarTarget,
    expected_digest: Option<String>,
}

#[derive(Clone, Debug)]
pub enum SidecarTarget {
    Http { infer: Url, ready: Url },
    Unix { socket: PathBuf },
}

impl Sidecar {
    fn parse(raw_url: &str, expected_digest: Option<String>) -> Result<Self, String> {
        Ok(Self {
            target: parse_sidecar_target(raw_url)?,
            expected_digest,
        })
    }

    fn digest_ok(&self, headers: &hyper::HeaderMap) -> bool {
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
        match call_sidecar(
            &self.client,
            sidecar,
            hyper::Method::GET,
            Duration::from_millis(100),
            Bytes::new(),
        )
        .await
        {
            Ok((status, headers, _)) if status.is_success() => sidecar.digest_ok(&headers),
            _ => false,
        }
    }

    async fn infer_on(
        &self,
        sidecar: &Sidecar,
        observations: &[Observation],
        timeout: Duration,
    ) -> Vec<ActionChunk> {
        let body = match serde_json::to_vec(&InferRequest {
            observations: observations.to_vec(),
        }) {
            Ok(body) => Bytes::from(body),
            Err(error) => {
                warn!(error = %error, "policy sidecar failed; dropping batch");
                return Vec::new();
            }
        };
        match call_sidecar(&self.client, sidecar, hyper::Method::POST, timeout, body).await {
            Ok((status, headers, body)) => {
                if !sidecar.digest_ok(&headers) {
                    warn!("policy digest mismatch; dropping batch");
                    return Vec::new();
                }
                if !status.is_success() {
                    warn!(status = %status, "policy sidecar failed; dropping batch");
                    return Vec::new();
                }
                match serde_json::from_slice::<InferResponse>(&body) {
                    Ok(body) => body.chunks,
                    Err(error) => {
                        warn!(error = %error, "policy sidecar failed; dropping batch");
                        Vec::new()
                    }
                }
            }
            Err(error) => {
                warn!(error = %error, "policy sidecar failed; dropping batch");
                Vec::new()
            }
        }
    }
}

async fn call_sidecar(
    client: &Client,
    sidecar: &Sidecar,
    method: hyper::Method,
    timeout: Duration,
    body: Bytes,
) -> Result<(hyper::StatusCode, hyper::HeaderMap, Bytes), String> {
    match &sidecar.target {
        SidecarTarget::Http { infer, ready } => {
            let url = if method == hyper::Method::GET {
                ready.clone()
            } else {
                infer.clone()
            };
            let mut request = client
                .request(reqwest_method(&method), url)
                .timeout(timeout);
            if method == hyper::Method::POST {
                request = request
                    .header(reqwest::header::CONTENT_TYPE, "application/json")
                    .body(body);
            }
            let response = request.send().await.map_err(|error| error.to_string())?;
            let status = response.status();
            let headers = response.headers().clone();
            let body = response.bytes().await.map_err(|error| error.to_string())?;
            Ok((status, headers, body))
        }
        SidecarTarget::Unix { socket } => {
            let path = if method == hyper::Method::GET {
                "/readyz"
            } else {
                "/v1/infer"
            };
            unix_exchange(socket, method, path, body, timeout).await
        }
    }
}

fn reqwest_method(method: &hyper::Method) -> reqwest::Method {
    if *method == hyper::Method::GET {
        reqwest::Method::GET
    } else {
        reqwest::Method::POST
    }
}

async fn unix_exchange(
    socket: &Path,
    method: hyper::Method,
    path: &str,
    body: Bytes,
    timeout: Duration,
) -> Result<(hyper::StatusCode, hyper::HeaderMap, Bytes), String> {
    let stream = tokio::time::timeout(timeout, tokio::net::UnixStream::connect(socket))
        .await
        .map_err(|_| "unix sidecar connect timed out".to_string())?
        .map_err(|error| error.to_string())?;
    let io = hyper_util::rt::TokioIo::new(stream);
    let (mut sender, conn) = hyper::client::conn::http1::handshake(io)
        .await
        .map_err(|error| error.to_string())?;
    tokio::spawn(async move {
        let _ = conn.await;
    });
    let mut builder = hyper::Request::builder()
        .method(method.clone())
        .uri(path)
        .header(hyper::header::HOST, "localhost");
    if method == hyper::Method::POST {
        builder = builder.header(hyper::header::CONTENT_TYPE, "application/json");
    }
    let request = builder
        .body(Full::new(body))
        .map_err(|error| error.to_string())?;
    let response = tokio::time::timeout(timeout, sender.send_request(request))
        .await
        .map_err(|_| "unix sidecar request timed out".to_string())?
        .map_err(|error| error.to_string())?;
    let status = response.status();
    let headers = response.headers().clone();
    let body = response
        .into_body()
        .collect()
        .await
        .map_err(|error| error.to_string())?
        .to_bytes();
    Ok((status, headers, body))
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

/// `http://127.0.0.1|localhost|[::1]/...` or `unix:///absolute/path.sock`.
pub fn parse_sidecar_target(raw: &str) -> Result<SidecarTarget, String> {
    let url = Url::parse(raw).map_err(|error| error.to_string())?;
    match url.scheme() {
        "unix" => parse_unix_socket(&url),
        "http" => {
            let infer = parse_loopback_http_url(raw)?;
            let mut ready = infer.clone();
            ready.set_path("/readyz");
            ready.set_query(None);
            ready.set_fragment(None);
            Ok(SidecarTarget::Http { infer, ready })
        }
        _ => Err("policy URL must be http on loopback or unix:///path.sock".into()),
    }
}

fn parse_unix_socket(url: &Url) -> Result<SidecarTarget, String> {
    if url.has_host() {
        return Err("unix policy URL must not include a host".into());
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err("policy URL must not include credentials".into());
    }
    let path = url.path();
    if !path.starts_with('/') || path.contains("/../") || path.ends_with("/..") {
        return Err("unix policy URL must be an absolute socket path".into());
    }
    if path.len() < 2 {
        return Err("unix policy URL must be an absolute socket path".into());
    }
    Ok(SidecarTarget::Unix {
        socket: PathBuf::from(path),
    })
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
    use super::{HttpPolicy, parse_loopback_http_url, parse_sidecar_target};
    use crate::policy::{Policy, hold_chunk};
    use crate::protocol::{InferRequest, InferResponse, Observation, Proprioception};
    use axum::{
        Json, Router,
        routing::{get, post},
    };
    use chrono::Utc;
    use std::net::SocketAddr;
    use std::path::PathBuf;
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

    #[test]
    fn accepts_unix_socket() {
        assert!(parse_sidecar_target("unix:///tmp/vla.sock").is_ok());
        assert!(parse_sidecar_target("unix:///run/cerebral/policy.sock").is_ok());
    }

    #[test]
    fn rejects_unix_host_and_relative() {
        for raw in [
            "unix://127.0.0.1/tmp/vla.sock",
            "unix://localhost/tmp/vla.sock",
            "https://hosted-policy.example/v1/infer",
        ] {
            assert!(parse_sidecar_target(raw).is_err(), "{raw}");
        }
    }

    fn observation() -> Observation {
        let now = Utc::now();
        Observation {
            robot_id: "arm-01".into(),
            sequence: 3,
            captured_at: now,
            deadline_at: now + chrono::Duration::seconds(1),
            last_interval_ms: 0,
            cameras: Vec::new(),
            proprioception: Proprioception {
                joint_positions: vec![0.2],
                ..Proprioception::default()
            },
        }
    }

    fn sidecar_router(digest: Option<&'static str>, joint: f32) -> Router {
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
            )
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
            axum::serve(listener, sidecar_router(digest, joint))
                .await
                .unwrap();
        });
        addr
    }

    async fn sidecar_unix(digest: Option<&'static str>, joint: f32) -> PathBuf {
        let path = std::env::temp_dir().join(format!(
            "robot-inference-{}-{}.sock",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let _ = std::fs::remove_file(&path);
        let listener = tokio::net::UnixListener::bind(&path).unwrap();
        tokio::spawn(async move {
            axum::serve(listener, sidecar_router(digest, joint))
                .await
                .unwrap();
        });
        path
    }

    fn unix_url(path: &std::path::Path) -> String {
        format!("unix://{}", path.display())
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

    #[tokio::test]
    async fn unix_sidecar_returns_chunks() {
        let path = sidecar_unix(None, 9.0).await;
        let policy = HttpPolicy::new(&unix_url(&path)).unwrap();
        let chunks = policy
            .infer_batch(&[observation()], Duration::from_secs(1))
            .await;
        assert_eq!(chunks[0].steps[0].joint_positions, vec![9.0]);
        assert!(policy.ready().await);
        let _ = std::fs::remove_file(&path);
    }

    #[tokio::test]
    async fn missing_unix_socket_fails_closed() {
        let path = std::env::temp_dir().join(format!(
            "robot-inference-missing-{}-{}.sock",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        let policy = HttpPolicy::new(&unix_url(&path)).unwrap();
        assert!(!policy.ready().await);
        let chunks = policy
            .infer_batch(&[observation()], Duration::from_millis(50))
            .await;
        assert!(chunks.is_empty());
    }

    #[tokio::test]
    async fn unix_candidate_is_used_when_ready() {
        let current = sidecar_with(Some("sha256:current"), 1.0).await;
        let candidate = sidecar_unix(Some("sha256:next"), 9.0).await;
        let policy = HttpPolicy::with_candidate(
            &format!("http://{current}/v1/infer"),
            Some("sha256:current".into()),
            Some(&unix_url(&candidate)),
            Some("sha256:next".into()),
        )
        .unwrap();
        let chunks = policy
            .infer_batch(&[observation()], Duration::from_secs(1))
            .await;
        assert_eq!(chunks[0].steps[0].joint_positions, vec![9.0]);
        let _ = std::fs::remove_file(&candidate);
    }
}
