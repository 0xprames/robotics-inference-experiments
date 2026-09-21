use std::net::{IpAddr, SocketAddr};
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

/// PEM bundle for outbound mTLS. Observations are never part of this path.
#[derive(Clone, Debug)]
pub struct ReportTls {
    pub ca_pem: Vec<u8>,
    pub cert_pem: Vec<u8>,
    pub key_pem: Vec<u8>,
}

pub fn spawn_reporter(
    report_url: Url,
    node_id: String,
    node_version: String,
    interval: Duration,
    app: App,
    tls: Option<ReportTls>,
) {
    tokio::spawn(async move {
        let client = match report_client(report_url.scheme(), tls.as_ref()) {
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

pub fn report_client(scheme: &str, tls: Option<&ReportTls>) -> Result<Client, String> {
    let mut builder = Client::builder().no_proxy().tls_built_in_root_certs(false);
    if scheme == "https" {
        let tls = tls.ok_or_else(|| {
            "https --report-url requires --report-tls-ca, --report-tls-cert, and --report-tls-key"
                .to_string()
        })?;
        builder = builder
            .add_root_certificate(
                reqwest::Certificate::from_pem(&tls.ca_pem).map_err(|error| error.to_string())?,
            )
            .identity({
                let mut pem = tls.cert_pem.clone();
                pem.extend_from_slice(b"\n");
                pem.extend_from_slice(&tls.key_pem);
                reqwest::Identity::from_pem(&pem).map_err(|error| error.to_string())?
            });
    } else if tls.is_some() {
        return Err("report TLS files require an https --report-url".into());
    }
    builder.build().map_err(|error| error.to_string())
}

/// Site management URL: loopback or RFC1918 HTTP(S), never a public hostname.
pub fn parse_site_http_url(raw: &str) -> Result<Url, String> {
    let url = Url::parse(raw).map_err(|error| error.to_string())?;
    if url.scheme() != "http" && url.scheme() != "https" {
        return Err("report URL must be http or https on the site".into());
    }
    if !url.username().is_empty() || url.password().is_some() {
        return Err("report URL must not include credentials".into());
    }
    match url.host() {
        Some(Host::Domain("localhost")) => Ok(url),
        Some(Host::Ipv4(ip)) if is_site_ip(IpAddr::V4(ip)) => Ok(url),
        Some(Host::Ipv6(ip)) if is_site_ip(IpAddr::V6(ip)) => Ok(url),
        Some(Host::Ipv4(_)) | Some(Host::Ipv6(_)) => {
            Err("report URL must be loopback or a private site address".into())
        }
        _ => Err("report URL must be an IP on the site, not a public hostname".into()),
    }
}

/// Loopback or RFC1918 / unique-local. Rejects `0.0.0.0` and public addresses.
pub fn is_site_ip(ip: IpAddr) -> bool {
    match ip {
        IpAddr::V4(ip) => ip.is_loopback() || ip.is_private(),
        IpAddr::V6(ip) => ip.is_loopback() || ip.is_unique_local(),
    }
}

/// Robot-facing listen address: a site IP, never unspecified or public.
pub fn parse_site_bind(raw: &str) -> Result<SocketAddr, String> {
    let addr: SocketAddr = raw
        .parse()
        .map_err(|error| format!("invalid bind address: {error}"))?;
    if addr.ip().is_unspecified() || !is_site_ip(addr.ip()) {
        return Err(
            "bind address must be loopback or a private site IP, not 0.0.0.0 or a public address"
                .into(),
        );
    }
    Ok(addr)
}

#[cfg(test)]
mod tests {
    use super::{
        NodeReport, ReportTls, parse_site_bind, parse_site_http_url, report_client, spawn_reporter,
    };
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
        assert!(parse_site_http_url("https://127.0.0.1:9/v1/report").is_ok());
        assert!(parse_site_http_url("https://10.0.0.5:9/v1/report").is_ok());
        assert!(parse_site_http_url("http://8.8.8.8/v1/report").is_err());
        assert!(parse_site_http_url("https://control.example/v1/report").is_err());
        assert!(parse_site_http_url("https://api.openai.com/v1/report").is_err());
        assert!(parse_site_http_url("http://api.openai.com/v1/report").is_err());
    }

    #[test]
    fn site_bind_allows_private_and_rejects_public() {
        assert!(parse_site_bind("127.0.0.1:8080").is_ok());
        assert!(parse_site_bind("[::1]:50051").is_ok());
        assert!(parse_site_bind("10.0.0.5:8080").is_ok());
        assert!(parse_site_bind("192.168.1.2:8080").is_ok());
        assert!(parse_site_bind("172.16.0.9:50051").is_ok());
        assert!(parse_site_bind("[fd12:3456:789a::1]:8080").is_ok());
        for raw in [
            "0.0.0.0:8080",
            "[::]:8080",
            "8.8.8.8:8080",
            "1.1.1.1:50051",
            "localhost:8080",
        ] {
            assert!(parse_site_bind(raw).is_err(), "{raw}");
        }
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
            None,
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

    #[test]
    fn https_without_mtls_bundle_fails_closed() {
        assert!(report_client("https", None).is_err());
        assert!(report_client("http", None).is_ok());
    }

    fn mint_site_certs() -> (ReportTls, rustls::ServerConfig) {
        let _ = rustls::crypto::ring::default_provider().install_default();
        let mut ca_params = rcgen::CertificateParams::default();
        ca_params.is_ca = rcgen::IsCa::Ca(rcgen::BasicConstraints::Unconstrained);
        ca_params
            .distinguished_name
            .push(rcgen::DnType::CommonName, "site-ca");
        let ca_key = rcgen::KeyPair::generate().unwrap();
        let ca_cert = ca_params.self_signed(&ca_key).unwrap();

        let mut server_params =
            rcgen::CertificateParams::new(vec!["localhost".into(), "127.0.0.1".into()]).unwrap();
        server_params
            .distinguished_name
            .push(rcgen::DnType::CommonName, "report-server");
        let server_key = rcgen::KeyPair::generate().unwrap();
        let server_cert = server_params
            .signed_by(&server_key, &ca_cert, &ca_key)
            .unwrap();

        let mut client_params =
            rcgen::CertificateParams::new(vec!["robot-inference".into()]).unwrap();
        client_params
            .distinguished_name
            .push(rcgen::DnType::CommonName, "robot-inference");
        let client_key = rcgen::KeyPair::generate().unwrap();
        let client_cert = client_params
            .signed_by(&client_key, &ca_cert, &ca_key)
            .unwrap();

        let mut roots = rustls::RootCertStore::empty();
        roots
            .add(rustls::pki_types::CertificateDer::from(
                ca_cert.der().to_vec(),
            ))
            .unwrap();
        let verifier = rustls::server::WebPkiClientVerifier::builder(std::sync::Arc::new(roots))
            .build()
            .unwrap();
        let server_config = rustls::ServerConfig::builder()
            .with_client_cert_verifier(verifier)
            .with_single_cert(
                vec![rustls::pki_types::CertificateDer::from(
                    server_cert.der().to_vec(),
                )],
                rustls::pki_types::PrivateKeyDer::Pkcs8(
                    rustls::pki_types::PrivatePkcs8KeyDer::from(server_key.serialize_der()),
                ),
            )
            .unwrap();

        let tls = ReportTls {
            ca_pem: ca_cert.pem().into_bytes(),
            cert_pem: client_cert.pem().into_bytes(),
            key_pem: client_key.serialize_pem().into_bytes(),
        };
        (tls, server_config)
    }

    #[tokio::test]
    async fn mtls_reporter_posts_lifecycle_only() {
        let inbox: Arc<Mutex<Vec<Value>>> = Arc::new(Mutex::new(Vec::new()));
        let (tls, server_config) = mint_site_certs();
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let acceptor = tokio_rustls::TlsAcceptor::from(std::sync::Arc::new(server_config));
        let inbox_server = Arc::clone(&inbox);
        tokio::spawn(async move {
            loop {
                let Ok((stream, _)) = listener.accept().await else {
                    break;
                };
                let acceptor = acceptor.clone();
                let inbox_server = Arc::clone(&inbox_server);
                tokio::spawn(async move {
                    use tokio::io::{AsyncReadExt, AsyncWriteExt};
                    let Ok(mut tls_stream) = acceptor.accept(stream).await else {
                        return;
                    };
                    let mut buf = vec![0_u8; 16_384];
                    let Ok(n) = tls_stream.read(&mut buf).await else {
                        return;
                    };
                    let text = String::from_utf8_lossy(&buf[..n]);
                    if let Some(index) = text.find("\r\n\r\n") {
                        if let Ok(body) =
                            serde_json::from_slice::<Value>(text[index + 4..].as_bytes())
                        {
                            inbox_server.lock().expect("inbox").push(body);
                        }
                    }
                    let _ = tls_stream
                        .write_all(
                            b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\nConnection: close\r\n\r\n",
                        )
                        .await;
                });
            }
        });
        let app = App::new(Config::default(), Arc::new(HoldPolicy::default()));
        let url = format!("https://localhost:{}/v1/report", addr.port());
        spawn_reporter(
            parse_site_http_url(&url).unwrap(),
            "cell-1".into(),
            "0.1.0".into(),
            Duration::from_millis(40),
            app,
            Some(tls),
        );
        let deadline = tokio::time::Instant::now() + Duration::from_secs(3);
        let body = loop {
            if let Some(body) = inbox.lock().expect("inbox").first().cloned() {
                break body;
            }
            if tokio::time::Instant::now() > deadline {
                panic!("no mTLS report received");
            }
            tokio::time::sleep(Duration::from_millis(20)).await;
        };
        let report: NodeReport = serde_json::from_value(body.clone()).unwrap();
        assert_eq!(report.node_id, "cell-1");
        assert!(body.get("cameras").is_none());
        assert!(!body.to_string().contains("joint"));
    }
}
