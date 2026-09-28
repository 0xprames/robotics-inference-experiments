use serde_json::{Value, json};
use url::{Host, Url};

use crate::protocol::{ActionChunk, ActionStep, Observation};

/// Generation sidecar target. Loopback only; `hold` is the CI stand-in.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum LerobotBackend {
    Hold,
    Http(Url),
}

/// `hold` or loopback `http://`. Never a cloud, LAN, or TLS host.
pub fn parse_lerobot_backend(raw: &str) -> Result<LerobotBackend, String> {
    let raw = raw.trim();
    if raw.eq_ignore_ascii_case("hold") {
        return Ok(LerobotBackend::Hold);
    }
    if raw.starts_with("https://") || raw.starts_with("wss://") || raw.starts_with("ws://") {
        return Err("LeRobot backend must be hold or loopback http".into());
    }
    if raw.starts_with("http://") {
        return Ok(LerobotBackend::Http(parse_loopback(&raw[7..])?));
    }
    Err("LeRobot backend must be hold or loopback http".into())
}

fn parse_loopback(rest: &str) -> Result<Url, String> {
    let url = Url::parse(&format!("http://{rest}")).map_err(|error| error.to_string())?;
    if !url.username().is_empty() || url.password().is_some() {
        return Err("LeRobot backend must not include credentials".into());
    }
    match url.host() {
        Some(Host::Domain("localhost")) => Ok(url),
        Some(Host::Ipv4(ip)) if ip.is_loopback() => Ok(url),
        Some(Host::Ipv6(ip)) if ip.is_loopback() => Ok(url),
        _ => Err("LeRobot backend must be loopback, not a routable address".into()),
    }
}

/// LeRobot-shaped observation. No robot_id, no deadline — generation does not own those.
pub fn observation_to_lerobot(observation: &Observation) -> Value {
    let mut payload = serde_json::Map::new();
    payload.insert(
        "observation.state".into(),
        json!(observation.proprioception.joint_positions),
    );
    for frame in &observation.cameras {
        let name = if frame.camera_id.is_empty() {
            "cam".to_string()
        } else {
            frame.camera_id.clone()
        };
        payload.insert(
            format!("observation.images.{name}"),
            json!(frame.jpeg_base64),
        );
    }
    Value::Object(payload)
}

/// Map a LeRobot `action` / `actions` body onto our chunk. Missing actions fail closed.
pub fn chunk_from_lerobot(observation: &Observation, body: &Value) -> Option<ActionChunk> {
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
    for key in ["actions", "action"] {
        if let Some(value) = body.get(key) {
            return rows_from_value(value);
        }
    }
    None
}

fn rows_from_value(value: &Value) -> Option<Vec<Vec<f32>>> {
    let action = value.as_array()?;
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
    use super::{
        LerobotBackend, chunk_from_lerobot, observation_to_lerobot, parse_lerobot_backend,
    };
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
                camera_id: String::new(),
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
        assert_eq!(parse_lerobot_backend("hold").unwrap(), LerobotBackend::Hold);
        assert!(matches!(
            parse_lerobot_backend("http://127.0.0.1:8000/act").unwrap(),
            LerobotBackend::Http(_)
        ));
    }

    #[test]
    fn rejects_cloud_and_tls() {
        for raw in [
            "https://huggingface.co/lerobot",
            "http://10.0.0.8:8000/act",
            "ws://127.0.0.1:8000",
            "http://8.8.8.8:80/act",
        ] {
            assert!(parse_lerobot_backend(raw).is_err(), "{raw}");
        }
    }

    #[test]
    fn payload_omits_robot_id_and_deadline() {
        let payload = observation_to_lerobot(&observation());
        let text = payload.to_string();
        assert!((payload["observation.state"][0].as_f64().unwrap() - 0.2).abs() < 1e-6);
        assert_eq!(payload["observation.images.cam"], json!("qq=="));
        assert!(payload.get("state").is_none());
        assert!(payload.get("images").is_none());
        assert!(payload.get("video").is_none());
        assert!(!text.contains("arm-01"));
        assert!(!text.contains("deadline"));
        assert!(!text.contains("captured_at"));
        assert!(!text.contains("robot_id"));
    }

    #[test]
    fn actions_become_chunk_steps() {
        let observation = observation();
        let chunk = chunk_from_lerobot(&observation, &json!({"action": [[0.1, 0.2], [0.3, 0.4]]}))
            .expect("chunk");
        assert_eq!(chunk.robot_id, "arm-01");
        assert_eq!(chunk.in_response_to_sequence, 7);
        assert_eq!(chunk.valid_until, observation.deadline_at);
        assert_eq!(chunk.steps[1].joint_positions, vec![0.3, 0.4]);
    }

    #[test]
    fn single_action_vector_is_one_step() {
        let chunk = chunk_from_lerobot(&observation(), &json!({"actions": [9.0, 8.0]})).unwrap();
        assert_eq!(chunk.steps[0].joint_positions, vec![9.0, 8.0]);
    }

    #[test]
    fn missing_actions_fail_closed() {
        assert!(chunk_from_lerobot(&observation(), &json!({})).is_none());
        assert!(chunk_from_lerobot(&observation(), &json!({"action": []})).is_none());
    }
}
