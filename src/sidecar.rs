use std::process::Stdio;
use std::sync::Mutex;
use std::time::Duration;

use async_trait::async_trait;
use tokio::process::{Child, Command};
use tracing::warn;

use crate::policy::Policy;
use crate::protocol::{ActionChunk, Observation};

const PROXY_VARS: &[&str] = &[
    "HTTP_PROXY",
    "HTTPS_PROXY",
    "ALL_PROXY",
    "http_proxy",
    "https_proxy",
    "all_proxy",
];

/// Whitespace-separated argv for `--policy-cmd`.
pub fn parse_policy_cmd(raw: &str) -> Result<Vec<String>, String> {
    let argv: Vec<String> = raw.split_whitespace().map(str::to_string).collect();
    if argv.is_empty() {
        return Err("policy command is empty".into());
    }
    Ok(argv)
}

/// Child VLA process. Killed when dropped. Not restarted.
pub struct SidecarChild {
    child: Mutex<Child>,
}

impl SidecarChild {
    pub fn spawn(argv: &[String]) -> Result<Self, String> {
        if argv.is_empty() {
            return Err("policy command is empty".into());
        }
        let mut command = Command::new(&argv[0]);
        command
            .args(&argv[1..])
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(Stdio::null())
            .kill_on_drop(true);
        for key in PROXY_VARS {
            command.env_remove(*key);
        }
        let child = command
            .spawn()
            .map_err(|error| format!("could not spawn policy command: {error}"))?;
        Ok(Self {
            child: Mutex::new(child),
        })
    }

    pub fn alive(&self) -> bool {
        let mut child = self.child.lock().expect("sidecar lock");
        match child.try_wait() {
            Ok(None) => true,
            Ok(Some(status)) => {
                warn!(?status, "policy sidecar exited");
                false
            }
            Err(error) => {
                warn!(error = %error, "policy sidecar wait failed");
                false
            }
        }
    }

    pub fn kill(&self) -> Result<(), String> {
        let mut child = self.child.lock().expect("sidecar lock");
        child
            .start_kill()
            .map_err(|error| format!("could not kill policy sidecar: {error}"))
    }
}

/// Fail closed if the spawned sidecar process has exited.
pub struct SupervisedPolicy<P> {
    inner: P,
    child: SidecarChild,
}

impl<P> SupervisedPolicy<P> {
    pub fn new(inner: P, child: SidecarChild) -> Self {
        Self { inner, child }
    }
}

#[async_trait]
impl<P: Policy> Policy for SupervisedPolicy<P> {
    async fn infer_batch(
        &self,
        observations: &[Observation],
        timeout: Duration,
    ) -> Vec<ActionChunk> {
        if !self.child.alive() {
            return Vec::new();
        }
        self.inner.infer_batch(observations, timeout).await
    }

    async fn ready(&self) -> bool {
        self.child.alive() && self.inner.ready().await
    }
}

#[cfg(test)]
mod tests {
    use super::{SidecarChild, SupervisedPolicy, parse_policy_cmd};
    use crate::policy::Policy;
    use crate::protocol::{Observation, Proprioception};
    use crate::runtime::HttpPolicy;
    use axum::{Json, Router, extract::State, routing::post};
    use chrono::Utc;
    use serde_json::{Value, json};
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    fn observation() -> Observation {
        let now = Utc::now();
        Observation {
            robot_id: "arm-01".into(),
            sequence: 1,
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

    fn unique_sock() -> std::path::PathBuf {
        std::env::temp_dir().join(format!(
            "robot-inference-cmd-{}-{}.sock",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ))
    }

    async fn wait_ready(policy: &impl Policy) {
        let deadline = tokio::time::Instant::now() + Duration::from_secs(5);
        while tokio::time::Instant::now() < deadline {
            if policy.ready().await {
                return;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        panic!("spawned sidecar was not ready");
    }

    fn openpi_script() -> String {
        format!("{}/examples/openpi_bridge.py", env!("CARGO_MANIFEST_DIR"))
    }

    fn spawn_openpi_bridge(sock: &std::path::Path, backend: &str) -> SupervisedPolicy<HttpPolicy> {
        let child = SidecarChild::spawn(&[
            "python3".into(),
            openpi_script(),
            "--bind".into(),
            format!("unix://{}", sock.display()),
            "--backend".into(),
            backend.into(),
        ])
        .unwrap();
        let inner = HttpPolicy::new(&format!("unix://{}", sock.display())).unwrap();
        SupervisedPolicy::new(inner, child)
    }

    fn groot_script() -> String {
        format!("{}/examples/groot_bridge.py", env!("CARGO_MANIFEST_DIR"))
    }

    fn spawn_groot_bridge(sock: &std::path::Path, backend: &str) -> SupervisedPolicy<HttpPolicy> {
        let child = SidecarChild::spawn(&[
            "python3".into(),
            groot_script(),
            "--bind".into(),
            format!("unix://{}", sock.display()),
            "--backend".into(),
            backend.into(),
        ])
        .unwrap();
        let inner = HttpPolicy::new(&format!("unix://{}", sock.display())).unwrap();
        SupervisedPolicy::new(inner, child)
    }

    fn tensorrt_script() -> String {
        format!("{}/examples/tensorrt_bridge.py", env!("CARGO_MANIFEST_DIR"))
    }

    fn spawn_tensorrt_bridge(
        sock: &std::path::Path,
        backend: &str,
    ) -> SupervisedPolicy<HttpPolicy> {
        let child = SidecarChild::spawn(&[
            "python3".into(),
            tensorrt_script(),
            "--bind".into(),
            format!("unix://{}", sock.display()),
            "--backend".into(),
            backend.into(),
        ])
        .unwrap();
        let inner = HttpPolicy::new(&format!("unix://{}", sock.display())).unwrap();
        SupervisedPolicy::new(inner, child)
    }

    fn lerobot_script() -> String {
        format!("{}/examples/lerobot_bridge.py", env!("CARGO_MANIFEST_DIR"))
    }

    fn spawn_lerobot_bridge(sock: &std::path::Path, backend: &str) -> SupervisedPolicy<HttpPolicy> {
        let child = SidecarChild::spawn(&[
            "python3".into(),
            lerobot_script(),
            "--bind".into(),
            format!("unix://{}", sock.display()),
            "--backend".into(),
            backend.into(),
        ])
        .unwrap();
        let inner = HttpPolicy::new(&format!("unix://{}", sock.display())).unwrap();
        SupervisedPolicy::new(inner, child)
    }

    #[test]
    fn parse_rejects_empty() {
        assert!(parse_policy_cmd("").is_err());
        assert!(parse_policy_cmd("   ").is_err());
    }

    #[test]
    fn parse_splits_argv() {
        assert_eq!(
            parse_policy_cmd("python3 examples/fake_vla.py --bind unix:///tmp/vla.sock").unwrap(),
            vec![
                "python3",
                "examples/fake_vla.py",
                "--bind",
                "unix:///tmp/vla.sock"
            ]
        );
    }

    #[test]
    fn missing_binary_fails_closed() {
        match SidecarChild::spawn(&["/no/such/robot-inference-vla".into()]) {
            Ok(_) => panic!("spawned missing binary"),
            Err(err) => assert!(err.contains("could not spawn"), "{err}"),
        }
    }

    #[tokio::test]
    async fn spawned_python_sidecar_returns_chunks() {
        let sock = unique_sock();
        let _ = std::fs::remove_file(&sock);
        let script = format!("{}/examples/fake_vla.py", env!("CARGO_MANIFEST_DIR"));
        let child = SidecarChild::spawn(&[
            "python3".into(),
            script,
            "--bind".into(),
            format!("unix://{}", sock.display()),
        ])
        .unwrap();
        let inner = HttpPolicy::new(&format!("unix://{}", sock.display())).unwrap();
        let policy = SupervisedPolicy::new(inner, child);
        wait_ready(&policy).await;
        let chunks = policy
            .infer_batch(&[observation()], Duration::from_secs(1))
            .await;
        assert_eq!(chunks[0].steps[0].joint_positions, vec![0.2]);
        let _ = std::fs::remove_file(&sock);
    }

    #[tokio::test]
    async fn spawned_openpi_bridge_returns_chunks() {
        let sock = unique_sock();
        let _ = std::fs::remove_file(&sock);
        let policy = spawn_openpi_bridge(&sock, "hold");
        wait_ready(&policy).await;
        let chunks = policy
            .infer_batch(&[observation()], Duration::from_secs(1))
            .await;
        assert_eq!(chunks[0].steps[0].joint_positions, vec![0.2]);
        let _ = std::fs::remove_file(&sock);
    }

    #[tokio::test]
    async fn openpi_http_backend_feeds_chunks() {
        let seen = Arc::new(Mutex::new(None::<Value>));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let inbox = Arc::clone(&seen);
        tokio::spawn(async move {
            axum::serve(
                listener,
                Router::new()
                    .route("/infer", post(openpi_infer))
                    .with_state(inbox),
            )
            .await
            .unwrap();
        });
        let sock = unique_sock();
        let _ = std::fs::remove_file(&sock);
        let policy = spawn_openpi_bridge(&sock, &format!("http://{addr}/infer"));
        wait_ready(&policy).await;
        let chunks = policy
            .infer_batch(&[observation()], Duration::from_secs(1))
            .await;
        assert_eq!(chunks[0].steps[0].joint_positions, vec![9.0, 8.0]);
        let payload = seen.lock().expect("inbox").clone().expect("payload");
        assert!(payload.get("robot_id").is_none());
        assert!(payload.get("deadline_at").is_none());
        assert!(payload.get("state").is_some());
        assert!(!payload.to_string().contains("arm-01"));
        let _ = std::fs::remove_file(&sock);
    }

    async fn openpi_infer(
        State(seen): State<Arc<Mutex<Option<Value>>>>,
        Json(body): Json<Value>,
    ) -> Json<Value> {
        *seen.lock().expect("inbox") = Some(body);
        Json(json!({"actions": [[9.0, 8.0]]}))
    }

    #[tokio::test]
    async fn openpi_down_backend_fails_closed() {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        drop(listener);
        let sock = unique_sock();
        let _ = std::fs::remove_file(&sock);
        let policy = spawn_openpi_bridge(&sock, &format!("http://{addr}/infer"));
        let deadline = tokio::time::Instant::now() + Duration::from_secs(3);
        while tokio::time::Instant::now() < deadline {
            if std::path::Path::new(&sock).exists() {
                break;
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(!policy.ready().await);
        let chunks = policy
            .infer_batch(&[observation()], Duration::from_millis(200))
            .await;
        assert!(chunks.is_empty());
        let _ = std::fs::remove_file(&sock);
    }

    #[tokio::test]
    async fn openpi_cloud_backend_fails_closed() {
        let sock = unique_sock();
        let _ = std::fs::remove_file(&sock);
        let policy = spawn_openpi_bridge(&sock, "http://8.8.8.8:80/infer");
        tokio::time::sleep(Duration::from_millis(150)).await;
        assert!(!policy.ready().await);
        let chunks = policy
            .infer_batch(&[observation()], Duration::from_millis(50))
            .await;
        assert!(chunks.is_empty());
        let _ = std::fs::remove_file(&sock);
        assert!(!std::path::Path::new(&sock).exists());
    }

    #[tokio::test]
    async fn spawned_groot_bridge_returns_chunks() {
        let sock = unique_sock();
        let _ = std::fs::remove_file(&sock);
        let policy = spawn_groot_bridge(&sock, "hold");
        wait_ready(&policy).await;
        let chunks = policy
            .infer_batch(&[observation()], Duration::from_secs(1))
            .await;
        assert_eq!(chunks[0].steps[0].joint_positions, vec![0.2]);
        let _ = std::fs::remove_file(&sock);
    }

    #[tokio::test]
    async fn groot_http_backend_feeds_chunks() {
        let seen = Arc::new(Mutex::new(None::<Value>));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let inbox = Arc::clone(&seen);
        tokio::spawn(async move {
            axum::serve(
                listener,
                Router::new()
                    .route("/predict", post(groot_predict))
                    .with_state(inbox),
            )
            .await
            .unwrap();
        });
        let sock = unique_sock();
        let _ = std::fs::remove_file(&sock);
        let policy = spawn_groot_bridge(&sock, &format!("http://{addr}/predict"));
        wait_ready(&policy).await;
        let chunks = policy
            .infer_batch(&[observation()], Duration::from_secs(1))
            .await;
        assert_eq!(chunks[0].steps[0].joint_positions, vec![9.0, 8.0]);
        let payload = seen.lock().expect("inbox").clone().expect("payload");
        assert!(payload.get("robot_id").is_none());
        assert!(payload.get("deadline_at").is_none());
        assert!(payload.get("images").is_none());
        assert!(payload.get("video").is_some());
        assert!(payload.get("state").is_some());
        assert!(!payload.to_string().contains("arm-01"));
        let _ = std::fs::remove_file(&sock);
    }

    async fn groot_predict(
        State(seen): State<Arc<Mutex<Option<Value>>>>,
        Json(body): Json<Value>,
    ) -> Json<Value> {
        *seen.lock().expect("inbox") = Some(body);
        Json(json!({"action_pred": [[9.0, 8.0]]}))
    }

    #[tokio::test]
    async fn groot_cloud_backend_fails_closed() {
        let sock = unique_sock();
        let _ = std::fs::remove_file(&sock);
        let policy = spawn_groot_bridge(&sock, "http://8.8.8.8:80/predict");
        tokio::time::sleep(Duration::from_millis(150)).await;
        assert!(!policy.ready().await);
        let chunks = policy
            .infer_batch(&[observation()], Duration::from_millis(50))
            .await;
        assert!(chunks.is_empty());
        let _ = std::fs::remove_file(&sock);
        assert!(!std::path::Path::new(&sock).exists());
    }

    #[tokio::test]
    async fn spawned_tensorrt_bridge_returns_chunks() {
        let sock = unique_sock();
        let _ = std::fs::remove_file(&sock);
        let policy = spawn_tensorrt_bridge(&sock, "hold");
        wait_ready(&policy).await;
        let chunks = policy
            .infer_batch(&[observation()], Duration::from_secs(1))
            .await;
        assert_eq!(chunks[0].steps[0].joint_positions, vec![0.2]);
        let _ = std::fs::remove_file(&sock);
    }

    #[tokio::test]
    async fn tensorrt_http_backend_feeds_chunks() {
        let seen = Arc::new(Mutex::new(None::<Value>));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let inbox = Arc::clone(&seen);
        tokio::spawn(async move {
            axum::serve(
                listener,
                Router::new()
                    .route("/v2/models/vla/infer", post(tensorrt_infer))
                    .with_state(inbox),
            )
            .await
            .unwrap();
        });
        let sock = unique_sock();
        let _ = std::fs::remove_file(&sock);
        let policy = spawn_tensorrt_bridge(&sock, &format!("http://{addr}/v2/models/vla/infer"));
        wait_ready(&policy).await;
        let chunks = policy
            .infer_batch(&[observation()], Duration::from_secs(1))
            .await;
        assert_eq!(chunks[0].steps[0].joint_positions, vec![9.0, 8.0]);
        let payload = seen.lock().expect("inbox").clone().expect("payload");
        assert!(payload.get("id").is_none());
        assert!(payload.get("robot_id").is_none());
        assert!(payload.get("deadline_at").is_none());
        assert_eq!(payload["inputs"][0]["name"], json!("state"));
        assert!(!payload.to_string().contains("arm-01"));
        let _ = std::fs::remove_file(&sock);
    }

    async fn tensorrt_infer(
        State(seen): State<Arc<Mutex<Option<Value>>>>,
        Json(body): Json<Value>,
    ) -> Json<Value> {
        *seen.lock().expect("inbox") = Some(body);
        Json(json!({
            "outputs": [{
                "name": "actions",
                "shape": [1, 2],
                "datatype": "FP32",
                "data": [9.0, 8.0]
            }]
        }))
    }

    #[tokio::test]
    async fn tensorrt_cloud_backend_fails_closed() {
        let sock = unique_sock();
        let _ = std::fs::remove_file(&sock);
        let policy = spawn_tensorrt_bridge(&sock, "http://8.8.8.8:8000/v2/models/vla/infer");
        tokio::time::sleep(Duration::from_millis(150)).await;
        assert!(!policy.ready().await);
        let chunks = policy
            .infer_batch(&[observation()], Duration::from_millis(50))
            .await;
        assert!(chunks.is_empty());
        let _ = std::fs::remove_file(&sock);
        assert!(!std::path::Path::new(&sock).exists());
    }

    #[tokio::test]
    async fn spawned_lerobot_bridge_returns_chunks() {
        let sock = unique_sock();
        let _ = std::fs::remove_file(&sock);
        let policy = spawn_lerobot_bridge(&sock, "hold");
        wait_ready(&policy).await;
        let chunks = policy
            .infer_batch(&[observation()], Duration::from_secs(1))
            .await;
        assert_eq!(chunks[0].steps[0].joint_positions, vec![0.2]);
        let _ = std::fs::remove_file(&sock);
    }

    #[tokio::test]
    async fn lerobot_http_backend_feeds_chunks() {
        let seen = Arc::new(Mutex::new(None::<Value>));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let inbox = Arc::clone(&seen);
        tokio::spawn(async move {
            axum::serve(
                listener,
                Router::new()
                    .route("/act", post(lerobot_act))
                    .with_state(inbox),
            )
            .await
            .unwrap();
        });
        let sock = unique_sock();
        let _ = std::fs::remove_file(&sock);
        let policy = spawn_lerobot_bridge(&sock, &format!("http://{addr}/act"));
        wait_ready(&policy).await;
        let chunks = policy
            .infer_batch(&[observation()], Duration::from_secs(1))
            .await;
        assert_eq!(chunks[0].steps[0].joint_positions, vec![9.0, 8.0]);
        let payload = seen.lock().expect("inbox").clone().expect("payload");
        assert!(payload.get("robot_id").is_none());
        assert!(payload.get("deadline_at").is_none());
        assert!(payload.get("state").is_none());
        assert!(payload.get("observation.state").is_some());
        assert!(!payload.to_string().contains("arm-01"));
        let _ = std::fs::remove_file(&sock);
    }

    async fn lerobot_act(
        State(seen): State<Arc<Mutex<Option<Value>>>>,
        Json(body): Json<Value>,
    ) -> Json<Value> {
        *seen.lock().expect("inbox") = Some(body);
        Json(json!({"action": [[9.0, 8.0]]}))
    }

    #[tokio::test]
    async fn lerobot_cloud_backend_fails_closed() {
        let sock = unique_sock();
        let _ = std::fs::remove_file(&sock);
        let policy = spawn_lerobot_bridge(&sock, "http://8.8.8.8:80/act");
        tokio::time::sleep(Duration::from_millis(150)).await;
        assert!(!policy.ready().await);
        let chunks = policy
            .infer_batch(&[observation()], Duration::from_millis(50))
            .await;
        assert!(chunks.is_empty());
        let _ = std::fs::remove_file(&sock);
        assert!(!std::path::Path::new(&sock).exists());
    }

    #[tokio::test]
    async fn killed_sidecar_fails_closed() {
        let sock = unique_sock();
        let _ = std::fs::remove_file(&sock);
        let script = format!("{}/examples/fake_vla.py", env!("CARGO_MANIFEST_DIR"));
        let child = SidecarChild::spawn(&[
            "python3".into(),
            script,
            "--bind".into(),
            format!("unix://{}", sock.display()),
        ])
        .unwrap();
        let inner = HttpPolicy::new(&format!("unix://{}", sock.display())).unwrap();
        let policy = SupervisedPolicy::new(inner, child);
        wait_ready(&policy).await;
        policy.child.kill().unwrap();
        tokio::time::sleep(Duration::from_millis(50)).await;
        assert!(!policy.ready().await);
        let chunks = policy
            .infer_batch(&[observation()], Duration::from_millis(50))
            .await;
        assert!(chunks.is_empty());
        let _ = std::fs::remove_file(&sock);
    }
}
