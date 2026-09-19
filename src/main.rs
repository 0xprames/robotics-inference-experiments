use std::sync::Arc;
use std::time::Duration;

use anyhow::{Context, Result};
use clap::{Parser, ValueEnum};
use tracing::info;
use tracing_subscriber::EnvFilter;

use robot_inference::{Config, HoldPolicy, HttpPolicy, Policy};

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
    #[arg(long, default_value = "127.0.0.1:8080")]
    bind: String,
    /// Milliseconds to wait after the first observation in a tick.
    #[arg(long, default_value_t = 8)]
    batch_window_ms: u64,
    /// Maximum robots inferred together.
    #[arg(long, default_value_t = 8)]
    max_batch: usize,
    /// Refuse a new robot while chunk p99 exceeds this many milliseconds.
    #[arg(long, default_value_t = 25)]
    admit_p99_ms: u64,
    /// Samples required before p99 is used for admission.
    #[arg(long, default_value_t = 16)]
    min_samples: usize,
    /// Robots allowed before the p99 gate. Default one.
    #[arg(long, default_value_t = 1)]
    warmup_robots: usize,
    /// Cap on policy time for a batch (also clamped to the earliest deadline).
    #[arg(long, default_value_t = 40)]
    policy_timeout_ms: u64,
    /// `hold` copies joints. `http` calls a loopback VLA sidecar.
    #[arg(long, value_enum, default_value_t = PolicyKind::Hold)]
    policy: PolicyKind,
    /// Loopback URL for `--policy http`, e.g. http://127.0.0.1:9000/v1/infer
    #[arg(long, required_if_eq("policy", "http"))]
    policy_url: Option<String>,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .init();

    let cli = Cli::parse();
    let config = Config {
        batch_window: Duration::from_millis(cli.batch_window_ms),
        max_batch: cli.max_batch,
        admit_p99: Duration::from_millis(cli.admit_p99_ms),
        min_samples: cli.min_samples,
        warmup_robots: cli.warmup_robots,
        queue_depth: 256,
        policy_timeout: Duration::from_millis(cli.policy_timeout_ms),
    };
    let policy: Arc<dyn Policy> = match cli.policy {
        PolicyKind::Hold => Arc::new(HoldPolicy::default()),
        PolicyKind::Http => {
            let url = cli
                .policy_url
                .as_deref()
                .ok_or_else(|| anyhow::anyhow!("--policy-url is required with --policy http"))?;
            Arc::new(HttpPolicy::new(url).map_err(anyhow::Error::msg)?)
        }
    };
    let listener = tokio::net::TcpListener::bind(&cli.bind)
        .await
        .with_context(|| format!("could not bind {}", cli.bind))?;
    info!(
        listen = %cli.bind,
        batch_window_ms = cli.batch_window_ms,
        max_batch = cli.max_batch,
        admit_p99_ms = cli.admit_p99_ms,
        policy = ?cli.policy,
        "robot-inference listening"
    );
    axum::serve(
        listener,
        robot_inference::router_with_policy(config, policy),
    )
    .with_graceful_shutdown(shutdown())
    .await
    .context("HTTP server failed")
}

async fn shutdown() {
    let _ = tokio::signal::ctrl_c().await;
}
