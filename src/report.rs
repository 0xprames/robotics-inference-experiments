use std::time::Duration;

use reqwest::Client;
use serde::{Deserialize, Serialize};
use tokio::time::MissedTickBehavior;
use tracing::{info, warn};
use url::{Host, Url};

use crate::app::App;

/// Lifecycle-only outbound report. Cameras, joints, and chunks are not fields.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct NodeReport {
    pub node_id: String,
    pub node_version: String,
    pub report_id: u64,
    pub state: String,
    pub consecutive_failures: u32,
}

pub fn spawn_reporter(
    report_url: Url,
    node_id: String,
    node_version: String,
    interval: Duration,
    app: App,
) {
    tokio::spawn(async move {
        let client = match Client::builder().no_proxy().build() {
            Ok(client) => client,
            Err(error) => {
                warn!(error = %error, "could not build report client");
                return;
            }
        };
        let mut ticker = tokio::time::interval(interval.max(Duration::from_millis(50)));
        ticker.set_missed_tick_behavior(MissedTickBehavior::Delay);
        let mut report_id = 0_u64;
        loop {
            ticker.tick().await;
            report_id += 1;
            let ready = app.policy.ready().await;
            let report = NodeReport {
                node_id: node_id.clone(),
                node_version: node_version.clone(),
                report_id,
                state: if ready {
                    "ready".into()
                } else {
                    "unavailable".into()
                },
                consecutive_failures: app.metrics.consecutive_failures(),
            };
            match client
                .post(report_url.clone())
                .timeout(Duration::from_secs(2))
                .json(&report)
                .send()
                .await
            {
                Ok(response) if response.status().is_success() => {
                    info!(report_id, state = %report.state, "node report");
                }
                Ok(response) => {
                    warn!(status = %response.status(), "node report rejected");
                }
                Err(error) => {
                    warn!(error = %error, "node report failed");
                }
            }
        }
    });
}

/// Site management URL: loopback or RFC1918 HTTP, never a public hostname.
pub fn parse_site_http_url(raw: &str) -> Result<Url, String> {
    let url = Url::parse(raw).map_err(|error| error.to_string())?;
    if url.scheme() != "http" {
        return Err("report URL must be http on the site".into());
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err("report URL must not include credentials".into());
    }
    match url.host() {
        Some(Host::Domain("localhost")) => Ok(url),
        Some(Host::Ipv4(ip)) if ip.is_loopback() || ip.is_private() => Ok(url),
        Some(Host::Ipv6(ip)) if ip.is_loopback() || ip.is_unique_local() => Ok(url),
        Some(Host::Ipv4(_)) | Some(Host::Ipv6(_)) => {
            Err("report URL must be loopback or a private site address".into())
        }
        _ => Err("report URL must be an IP on the site, not a public hostname".into()),
    }
}

#[cfg(test)]
mod tests {
    use super::{NodeReport, parse_site_http_url, spawn_reporter};
    use crate::app::App;
    use crate::config::Config;
    use crate::policy::HoldPolicy;
    use axum::{Json, Router, extract::State, routing::post};
    use serde_json::Value;
    use std::sync::{Arc, Mutex};
    use std::time::Duration;

    #[test]
    fn report_json_has_no_observation_fields() {
        let report = NodeReport {
            node_id: "cell-1".into(),
            node_version: "0.1.0".into(),
            report_id: 2,
            state: "ready".into(),
            consecutive_failures: 0,
        };
        let value = serde_json::to_value(&report).unwrap();
        assert!(value.get("cameras").is_none());
        assert!(value.get("joints").is_none());
        assert!(value.get("proprioception").is_none());
        assert!(value.get("upstream").is_none());
        assert!(
            serde_json::from_value::<NodeReport>(serde_json::json!({
                "node_id": "cell-1",
                "node_version": "0.1.0",
                "report_id": 1,
                "state": "ready",
                "consecutive_failures": 0,
                "cameras": []
            }))
            .is_err()
        );
    }

    #[test]
    fn site_url_allows_private_and_rejects_cloud() {
        assert!(parse_site_http_url("http://127.0.0.1:9/v1/report").is_ok());
        assert!(parse_site_http_url("http://10.0.0.5:9/v1/report").is_ok());
        assert!(parse_site_http_url("http://192.168.1.2:9/v1/report").is_ok());
        assert!(parse_site_http_url("http://8.8.8.8/v1/report").is_err());
        assert!(parse_site_http_url("https://control.example/v1/report").is_err());
        assert!(parse_site_http_url("http://api.openai.com/v1/report").is_err());
    }

    #[tokio::test]
    async fn reporter_posts_lifecycle_only() {
        let inbox: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let inbox_server = Arc::clone(&inbox);
        tokio::spawn(async move {
            axum::serve(
                listener,
                Router::new()
                    .route(
                        "/v1/report",
                        post(
                            |State(inbox): State<Arc<Mutex<Vec<Value>>>>,
                             Json(body): Json<Value>| async move {
                                inbox.lock().expect("inbox").push(body);
                            },
                        ),
                    )
                    .with_state(inbox_server),
            )
            .await
            .unwrap();
        });
        let app = App::new(Config::default(), Arc::new(HoldPolicy::default()));
        let url = format!("http://{addr}/v1/report");
        spawn_reporter(
            parse_site_http_url(&url).unwrap(),
            "cell-1".into(),
            "0.1.0".into(),
            Duration::from_millis(40),
            app,
        );
        let deadline = tokio::time::Instant::now() + Duration::from_secs(2);
        let body = loop {
            if let Some(body) = inbox.lock().expect("inbox").first().cloned() {
                break body;
            }
            if tokio::time::Instant::now() > deadline {
                panic!("no report received");
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        };
        let report: NodeReport = serde_json::from_value(body.clone()).unwrap();
        assert_eq!(report.node_id, "cell-1");
        assert_eq!(report.state, "ready");
        assert!(body.get("cameras").is_none());
        assert!(body.get("jpeg").is_none());
        assert!(!body.to_string().contains("joint"));
    }
}
