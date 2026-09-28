use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result, bail};
use clap::{Parser, ValueEnum};
use tokio::sync::Notify;
use tracing::info;
use tracing_subscriber::EnvFilter;

use robot_inference::{
    App, Config, HoldPolicy, HttpPolicy, Policy, ReportTls, SidecarChild, SupervisedPolicy,
    parse_policy_cmd, parse_site_bind, parse_site_http_url, resolve_digest, router_from_app,
    serve_grpc, serve_http, spawn_reporter,
};

#[derive(Clone, Copy, Debug, Default, ValueEnum)]
enum PolicyKind {
    #[default]
    Hold,
    Http,
}

#[derive(Parser)]
#[command(
    version,
    about = "On-site GPU multiplexing for robot fleets — late actions expire"
)]
struct Cli {
    /// Robot-facing HTTP listen address. Loopback or RFC1918; not 0.0.0.0.
    #[arg(long, default_value = "127.0.0.1:8080")]
    bind: String,
    /// Robot-facing gRPC listen address. Loopback or RFC1918; not 0.0.0.0.
    #[arg(long, default_value = "127.0.0.1:50051")]
    grpc_bind: String,
    /// Milliseconds to wait after the first observation in a tick.
    #[arg(long, default_value_t = 8)]
    batch_window_ms: u64,
    /// Milliseconds reserved for the last hop (factory RF). Wait, infer, and delivery cannot spend it. Zero on LAN.
    #[arg(long, default_value_t = 0)]
    radio_budget_ms: u64,
    /// Maximum robots inferred together. Extra waiters are served earliest need first.
    #[arg(long, default_value_t = 8)]
    max_batch: usize,
    /// Distinct robots that may wait behind an in-flight batch. Overflow is 204 / silence.
    #[arg(long, default_value_t = 256)]
    queue_depth: usize,
    /// Refuse a new robot while chunk p99 exceeds this many milliseconds.
    #[arg(long, default_value_t = 25)]
    admit_p99_ms: u64,
    /// Samples required before p99 is used for admission.
    #[arg(long, default_value_t = 16)]
    min_samples: usize,
    /// Robots allowed before the p99 gate. Default one.
    #[arg(long, default_value_t = 1)]
    warmup_robots: usize,
    /// Cap on policy time for a batch (also clamped to the earliest deadline minus radio).
    #[arg(long, default_value_t = 40)]
    policy_timeout_ms: u64,
    /// Cameras allowed on one observation.
    #[arg(long, default_value_t = 8)]
    max_cameras: usize,
    /// Decoded JPEG bytes allowed per camera.
    #[arg(long, default_value_t = 524288)]
    max_jpeg_bytes: usize,
    /// Forget a robot_id after this many idle milliseconds. 0 never forgets.
    #[arg(long, default_value_t = 30000)]
    robot_idle_ms: u64,
    /// Drop a beat older than this many milliseconds. 0 never ages out.
    #[arg(long, default_value_t = 100)]
    max_age_ms: u64,
    /// Drop a beat whose deadline is farther than this many milliseconds. 0 never caps.
    #[arg(long, default_value_t = 250)]
    max_horizon_ms: u64,
    /// Joints allowed on one observation or action step.
    #[arg(long, default_value_t = 32)]
    max_joints: usize,
    /// Action steps allowed on one returned chunk.
    #[arg(long, default_value_t = 16)]
    max_steps: usize,
    /// Next sequence may advance by at most this. 0 never caps.
    #[arg(long, default_value_t = 8)]
    max_sequence_jump: u64,
    /// Bytes allowed in a robot_id. Empty ids are always rejected.
    #[arg(long, default_value_t = 64)]
    max_robot_id_bytes: usize,
    /// `hold` copies joints. `http` calls a loopback or unix VLA sidecar.
    #[arg(long, value_enum, default_value_t = PolicyKind::Hold)]
    policy: PolicyKind,
    /// Loopback HTTP or `unix:///path.sock` for `--policy http`.
    #[arg(long, required_if_eq("policy", "http"))]
    policy_url: Option<String>,
    /// Expected `x-policy-digest` from the sidecar. Mismatch fails closed.
    #[arg(long)]
    policy_digest: Option<String>,
    /// Loopback or unix candidate sidecar. Used when ready; otherwise current.
    #[arg(long)]
    policy_candidate_url: Option<String>,
    /// Expected digest for `--policy-candidate-url`.
    #[arg(long)]
    policy_candidate_digest: Option<String>,
    /// Local weights/engine file whose SHA-256 is the expected digest.
    #[arg(long)]
    policy_artifact: Option<std::path::PathBuf>,
    /// Candidate artifact file. Rolls back if missing or digest-mismatched.
    #[arg(long)]
    policy_candidate_artifact: Option<std::path::PathBuf>,
    /// Spawn this argv as the VLA sidecar. Killed when the node exits.
    #[arg(long, value_name = "ARGV")]
    policy_cmd: Option<String>,
    /// Outbound lifecycle reports only (loopback or RFC1918 HTTP/HTTPS).
    #[arg(long)]
    report_url: Option<String>,
    #[arg(long)]
    report_tls_ca: Option<std::path::PathBuf>,
    #[arg(long)]
    report_tls_cert: Option<std::path::PathBuf>,
    #[arg(long)]
    report_tls_key: Option<std::path::PathBuf>,
    /// Site CA that robot clients must present (mTLS on /v1/act, /v1/ros2, and Control).
    #[arg(long)]
    listen_tls_ca: Option<std::path::PathBuf>,
    #[arg(long)]
    listen_tls_cert: Option<std::path::PathBuf>,
    #[arg(long)]
    listen_tls_key: Option<std::path::PathBuf>,
    #[arg(long, default_value = "robot-inference")]
    node_id: String,
    #[arg(long, default_value_t = 5000)]
    report_interval_ms: u64,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .init();

    let cli = Cli::parse();
    if (cli.policy_digest.is_some()
        || cli.policy_candidate_url.is_some()
        || cli.policy_artifact.is_some()
        || cli.policy_cmd.is_some())
        && !matches!(cli.policy, PolicyKind::Http)
    {
        bail!("policy digest/artifact/candidate/cmd flags require --policy http");
    }
    if cli.policy_candidate_digest.is_some() && cli.policy_candidate_url.is_none() {
        bail!("--policy-candidate-digest requires --policy-candidate-url");
    }
    if cli.policy_candidate_artifact.is_some() && cli.policy_candidate_url.is_none() {
        bail!("--policy-candidate-artifact requires --policy-candidate-url");
    }
    let config = Config {
        batch_window: Duration::from_millis(cli.batch_window_ms),
        radio_budget: Duration::from_millis(cli.radio_budget_ms),
        max_batch: cli.max_batch,
        admit_p99: Duration::from_millis(cli.admit_p99_ms),
        min_samples: cli.min_samples,
        warmup_robots: cli.warmup_robots,
        queue_depth: cli.queue_depth,
        policy_timeout: Duration::from_millis(cli.policy_timeout_ms),
        max_cameras: cli.max_cameras,
        max_jpeg_bytes: cli.max_jpeg_bytes,
        robot_idle: Duration::from_millis(cli.robot_idle_ms),
        max_age: Duration::from_millis(cli.max_age_ms),
        max_horizon: Duration::from_millis(cli.max_horizon_ms),
        max_joints: cli.max_joints,
        max_steps: cli.max_steps,
        max_sequence_jump: cli.max_sequence_jump,
        max_robot_id_bytes: cli.max_robot_id_bytes,
    };
    let policy: Arc<dyn Policy> = match cli.policy {
        PolicyKind::Hold => Arc::new(HoldPolicy::default()),
        PolicyKind::Http => {
            let url = cli
                .policy_url
                .as_deref()
                .ok_or_else(|| anyhow::anyhow!("--policy-url is required with --policy http"))?;
            let digest = resolve_digest(cli.policy_digest.clone(), cli.policy_artifact.as_deref())
                .map_err(anyhow::Error::msg)?;
            let candidate_digest = resolve_digest(
                cli.policy_candidate_digest.clone(),
                cli.policy_candidate_artifact.as_deref(),
            )
            .map_err(anyhow::Error::msg)?;
            if let Some(digest) = digest.as_deref() {
                info!(%digest, "pinned policy artifact");
            }
            let http = HttpPolicy::with_candidate(
                url,
                digest,
                cli.policy_candidate_url.as_deref(),
                candidate_digest,
            )
            .map_err(anyhow::Error::msg)?;
            if let Some(raw) = cli.policy_cmd.as_deref() {
                let argv = parse_policy_cmd(raw).map_err(anyhow::Error::msg)?;
                info!(program = %argv[0], "spawning policy sidecar");
                let child = SidecarChild::spawn(&argv).map_err(anyhow::Error::msg)?;
                Arc::new(SupervisedPolicy::new(http, child)) as Arc<dyn Policy>
            } else {
                Arc::new(http)
            }
        }
    };
    let app = App::new(config, policy);
    if let Some(report_url) = cli.report_url.as_deref() {
        let url = parse_site_http_url(report_url).map_err(anyhow::Error::msg)?;
        let tls = load_report_tls(&cli, url.scheme())?;
        spawn_reporter(
            url,
            cli.node_id.clone(),
            env!("CARGO_PKG_VERSION").into(),
            Duration::from_millis(cli.report_interval_ms),
            app.clone(),
            tls,
        );
    }
    let bind = parse_site_bind(&cli.bind).map_err(anyhow::Error::msg)?;
    let grpc_addr = parse_site_bind(&cli.grpc_bind).map_err(anyhow::Error::msg)?;
    let listen_tls = load_listen_tls(&cli)?;
    let http_listener = tokio::net::TcpListener::bind(bind)
        .await
        .with_context(|| format!("could not bind {bind}"))?;
    let stop = Arc::new(Notify::new());
    {
        let stop = Arc::clone(&stop);
        tokio::spawn(async move {
            let _ = tokio::signal::ctrl_c().await;
            stop.notify_waiters();
        });
    }
    let stop_http = Arc::clone(&stop);
    let stop_grpc = Arc::clone(&stop);
    info!(
        listen = %bind,
        grpc = %grpc_addr,
        mtls = listen_tls.is_some(),
        batch_window_ms = cli.batch_window_ms,
        radio_budget_ms = cli.radio_budget_ms,
        max_batch = cli.max_batch,
        max_age_ms = cli.max_age_ms,
        max_horizon_ms = cli.max_horizon_ms,
        admit_p99_ms = cli.admit_p99_ms,
        policy = ?cli.policy,
        node_id = %cli.node_id,
        "robot-inference listening"
    );
    tokio::select! {
        result = serve_http(
            http_listener,
            router_from_app(app.clone()),
            async move { stop_http.notified().await },
            listen_tls.clone(),
        ) => {
            result.context("HTTP server failed")
        }
        result = serve_grpc(
            grpc_addr,
            app,
            async move { stop_grpc.notified().await },
            listen_tls,
        ) => {
            result.context("gRPC server failed")
        }
    }
}

fn load_report_tls(cli: &Cli, scheme: &str) -> Result<Option<ReportTls>> {
    let files = (
        cli.report_tls_ca.as_ref(),
        cli.report_tls_cert.as_ref(),
        cli.report_tls_key.as_ref(),
    );
    match (scheme, files) {
        ("https", (Some(ca), Some(cert), Some(key))) => Ok(Some(ReportTls {
            ca_pem: std::fs::read(ca).with_context(|| format!("read {}", ca.display()))?,
            cert_pem: std::fs::read(cert).with_context(|| format!("read {}", cert.display()))?,
            key_pem: std::fs::read(key).with_context(|| format!("read {}", key.display()))?,
        })),
        ("https", _) => bail!(
            "https --report-url requires --report-tls-ca, --report-tls-cert, and --report-tls-key"
        ),
        (_, (None, None, None)) => Ok(None),
        _ => bail!("report TLS files require an https --report-url"),
    }
}

fn load_listen_tls(cli: &Cli) -> Result<Option<ReportTls>> {
    match (
        cli.listen_tls_ca.as_ref(),
        cli.listen_tls_cert.as_ref(),
        cli.listen_tls_key.as_ref(),
    ) {
        (None, None, None) => Ok(None),
        (Some(ca), Some(cert), Some(key)) => Ok(Some(ReportTls {
            ca_pem: std::fs::read(ca).with_context(|| format!("read {}", ca.display()))?,
            cert_pem: std::fs::read(cert).with_context(|| format!("read {}", cert.display()))?,
            key_pem: std::fs::read(key).with_context(|| format!("read {}", key.display()))?,
        })),
        _ => bail!("--listen-tls-ca, --listen-tls-cert, and --listen-tls-key must be set together"),
    }
}
