use anyhow::{Context, Result};
use clap::Parser;
use tracing::info;
use tracing_subscriber::EnvFilter;

#[derive(Parser)]
#[command(
    version,
    about = "Site-local System 2: observations in, action chunks out"
)]
struct Cli {
    #[arg(long, default_value = "127.0.0.1:8080")]
    bind: String,
}

#[tokio::main]
async fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter(EnvFilter::try_from_default_env().unwrap_or_else(|_| "info".into()))
        .init();

    let cli = Cli::parse();
    let listener = tokio::net::TcpListener::bind(&cli.bind)
        .await
        .with_context(|| format!("could not bind {}", cli.bind))?;
    info!(listen = %cli.bind, "robot-inference listening");
    axum::serve(listener, robot_inference::router())
        .with_graceful_shutdown(shutdown())
        .await
        .context("HTTP server failed")
}

async fn shutdown() {
    let _ = tokio::signal::ctrl_c().await;
}
