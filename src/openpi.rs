use serde_json::{Value, json};
use url::{Host, Url};

use crate::protocol::{ActionChunk, ActionStep, Observation};

/// Generation sidecar target. Loopback only; `hold` is the CI stand-in.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OpenPiBackend {
    Hold,
    Http(Url),
    Websocket(Url),
}

/// `hold`, loopback `http://`, or loopback `ws://`. Never a cloud or LAN host.
pub fn parse_openpi_backend(raw: &str) -> Result<OpenPiBackend, String> {
    let raw = raw.trim();
    if raw.eq_ignore_ascii_case("hold") {
        return Ok(OpenPiBackend::Hold);
    }
    if raw.starts_with("wss://") || raw.starts_with("https://") {
        return Err("OpenPI backend must be hold, loopback http, or loopback ws".into());
    }
    if let Some(rest) = raw.strip_prefix("ws://") {
        let url = parse_loopback("http", rest)?;
        return Ok(OpenPiBackend::Websocket(url));
    }
    if raw.starts_with("http://") {
        return Ok(OpenPiBackend::Http(parse_loopback("http", &raw[7..])?));
    }
    Err("OpenPI backend must be hold, loopback http, or loopback ws".into())
}

fn parse_loopback(scheme: &str, rest: &str) -> Result<Url, String> {
    let url = Url::parse(&format!("{scheme}://{rest}")).map_err(|error| error.to_string())?;
    if !url.username().is_empty() || url.password().is_some() {
        return Err("OpenPI backend must not include credentials".into());
    }
    match url.host() {
        Some(Host::Domain("localhost")) => Ok(url),
        Some(Host::Ipv4(ip)) if ip.is_loopback() => Ok(url),
        Some(Host::Ipv6(ip)) if ip.is_loopback() => Ok(url),
        _ => Err("OpenPI backend must be loopback, not a routable address".into()),
    }
}

/// OpenPI-shaped observation. No robot_id, no deadline — generation does not own those.
pub fn observation_to_openpi(observation: &Observation) -> Value {
    let mut images = serde_json::Map::new();
    for frame in &observation.cameras {
        let name = if frame.camera_id.is_empty() {
            "cam".to_string()
        } else {
            frame.camera_id.clone()
        };
        images.insert(name, json!(frame.jpeg_base64));
    }
    json!({
        "state": observation.proprioception.joint_positions,
        "images": images,
    })
}

/// Map an OpenPI `actions` / `action` body onto our chunk. Missing actions fail closed.
pub fn chunk_from_openpi(observation: &Observation, body: &Value) -> Option<ActionChunk> {
    let rows = actions_from_body(body)?;
    if rows.is_empty() {
        return None;
    }
    Some(ActionChunk {
        robot_id: observation.robot_id.clone(),
        in_response_to_sequence: observation.sequence,
        valid_until: observation.deadline_at,
        steps: rows
            .into_iter()
            .map(|joint_positions| ActionStep {
                joint_positions,
                duration_ms: 50,
            })
            .collect(),
    })
}

fn actions_from_body(body: &Value) -> Option<Vec<Vec<f32>>> {
    if let Some(rows) = body.get("actions").and_then(Value::as_array) {
        return parse_rows(rows);
    }
    let action = body.get("action").and_then(Value::as_array)?;
    if action.first().is_some_and(Value::is_number) {
        return Some(vec![parse_row(action)?]);
    }
    parse_rows(action)
}

fn parse_rows(rows: &[Value]) -> Option<Vec<Vec<f32>>> {
    rows.iter().map(|row| parse_row(row.as_array()?)).collect()
}

fn parse_row(row: &[Value]) -> Option<Vec<f32>> {
    row.iter()
        .map(|value| Some(value.as_f64()? as f32))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{OpenPiBackend, chunk_from_openpi, observation_to_openpi, parse_openpi_backend};
    use crate::protocol::{CameraFrame, Observation, Proprioception};
    use chrono::Utc;
    use serde_json::json;

    fn observation() -> Observation {
        let now = Utc::now();
        Observation {
            robot_id: "arm-01".into(),
            sequence: 7,
            captured_at: now,
            deadline_at: now + chrono::Duration::milliseconds(80),
            last_interval_ms: 0,
            cameras: vec![CameraFrame {
                camera_id: "wrist".into(),
                jpeg_base64: "qq==".into(),
                width: 1,
                height: 1,
            }],
            proprioception: Proprioception {
                joint_positions: vec![0.2, -0.4],
                ..Proprioception::default()
            },
        }
    }

    #[test]
    fn accepts_hold_and_loopback() {
        assert_eq!(parse_openpi_backend("hold").unwrap(), OpenPiBackend::Hold);
        assert!(matches!(
            parse_openpi_backend("http://127.0.0.1:8000/infer").unwrap(),
            OpenPiBackend::Http(_)
        ));
        assert!(matches!(
            parse_openpi_backend("ws://localhost:8000").unwrap(),
            OpenPiBackend::Websocket(_)
        ));
    }

    #[test]
    fn rejects_cloud_and_tls() {
        for raw in [
            "https://openpi.example/infer",
            "wss://127.0.0.1:8000",
            "http://10.0.0.8:8000/infer",
            "ws://8.8.8.8:8000",
            "http://api.openai.com/v1/infer",
        ] {
            assert!(parse_openpi_backend(raw).is_err(), "{raw}");
        }
    }

    #[test]
    fn payload_omits_robot_id_and_deadline() {
        let payload = observation_to_openpi(&observation());
        let text = payload.to_string();
        let state = payload["state"].as_array().expect("state");
        assert!((state[0].as_f64().unwrap() - 0.2).abs() < 1e-6);
        assert!((state[1].as_f64().unwrap() + 0.4).abs() < 1e-6);
        assert_eq!(payload["images"]["wrist"], json!("qq=="));
        assert!(!text.contains("arm-01"));
        assert!(!text.contains("deadline"));
        assert!(!text.contains("captured_at"));
    }

    #[test]
    fn actions_become_chunk_steps() {
        let observation = observation();
        let chunk = chunk_from_openpi(&observation, &json!({"actions": [[0.1, 0.2], [0.3, 0.4]]}))
            .expect("chunk");
        assert_eq!(chunk.robot_id, "arm-01");
        assert_eq!(chunk.in_response_to_sequence, 7);
        assert_eq!(chunk.valid_until, observation.deadline_at);
        assert_eq!(chunk.steps.len(), 2);
        assert_eq!(chunk.steps[1].joint_positions, vec![0.3, 0.4]);
        assert_eq!(chunk.steps[0].duration_ms, 50);
    }

    #[test]
    fn single_action_vector_is_one_step() {
        let chunk = chunk_from_openpi(&observation(), &json!({"action": [9.0, 8.0]})).unwrap();
        assert_eq!(chunk.steps[0].joint_positions, vec![9.0, 8.0]);
    }

    #[test]
    fn missing_actions_fail_closed() {
        assert!(chunk_from_openpi(&observation(), &json!({})).is_none());
        assert!(chunk_from_openpi(&observation(), &json!({"actions": []})).is_none());
    }
}
