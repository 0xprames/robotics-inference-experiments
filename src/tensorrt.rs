use serde_json::{Value, json};
use url::{Host, Url};

use crate::protocol::{ActionChunk, ActionStep, Observation};

/// Generation sidecar target. Loopback only; `hold` is the CI stand-in.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum TensorRtBackend {
    Hold,
    Http(Url),
}

/// `hold` or loopback `http://`. Never a cloud, LAN, or TLS host.
pub fn parse_tensorrt_backend(raw: &str) -> Result<TensorRtBackend, String> {
    let raw = raw.trim();
    if raw.eq_ignore_ascii_case("hold") {
        return Ok(TensorRtBackend::Hold);
    }
    if raw.starts_with("https://") || raw.starts_with("wss://") || raw.starts_with("ws://") {
        return Err("TensorRT backend must be hold or loopback http".into());
    }
    if raw.starts_with("http://") {
        return Ok(TensorRtBackend::Http(parse_loopback(&raw[7..])?));
    }
    Err("TensorRT backend must be hold or loopback http".into())
}

fn parse_loopback(rest: &str) -> Result<Url, String> {
    let url = Url::parse(&format!("http://{rest}")).map_err(|error| error.to_string())?;
    if !url.username().is_empty() || url.password().is_some() {
        return Err("TensorRT backend must not include credentials".into());
    }
    match url.host() {
        Some(Host::Domain("localhost")) => Ok(url),
        Some(Host::Ipv4(ip)) if ip.is_loopback() => Ok(url),
        Some(Host::Ipv6(ip)) if ip.is_loopback() => Ok(url),
        _ => Err("TensorRT backend must be loopback, not a routable address".into()),
    }
}

/// Triton-shaped infer request. No robot_id, no deadline — the engine does not own those.
pub fn observation_to_tensorrt(observation: &Observation) -> Value {
    let state = &observation.proprioception.joint_positions;
    let mut inputs = vec![json!({
        "name": "state",
        "shape": [state.len()],
        "datatype": "FP32",
        "data": state,
    })];
    for frame in &observation.cameras {
        let name = if frame.camera_id.is_empty() {
            "video".to_string()
        } else {
            frame.camera_id.clone()
        };
        inputs.push(json!({
            "name": name,
            "shape": [1],
            "datatype": "BYTES",
            "data": [frame.jpeg_base64],
        }));
    }
    json!({ "inputs": inputs })
}

/// Map a Triton `outputs` body onto our chunk. Missing actions fail closed.
pub fn chunk_from_tensorrt(observation: &Observation, body: &Value) -> Option<ActionChunk> {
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
    let outputs = body.get("outputs")?.as_array()?;
    let named = outputs.iter().find(|output| {
        matches!(
            output.get("name").and_then(Value::as_str),
            Some("actions" | "action" | "output")
        )
    });
    rows_from_output(named.or_else(|| outputs.first())?)
}

fn rows_from_output(output: &Value) -> Option<Vec<Vec<f32>>> {
    let data = output.get("data")?.as_array()?;
    if data.is_empty() {
        return None;
    }
    if data.first().is_some_and(Value::is_array) {
        return parse_rows(data);
    }
    let flat: Vec<f32> = data
        .iter()
        .map(|value| Some(value.as_f64()? as f32))
        .collect::<Option<_>>()?;
    if let Some(shape) = output.get("shape").and_then(Value::as_array) {
        if shape.len() >= 2 {
            let cols = shape.last()?.as_u64()? as usize;
            if cols == 0 || !flat.len().is_multiple_of(cols) {
                return None;
            }
            return Some(flat.chunks(cols).map(|chunk| chunk.to_vec()).collect());
        }
    }
    Some(vec![flat])
}

fn parse_rows(rows: &[Value]) -> Option<Vec<Vec<f32>>> {
    rows.iter()
        .map(|row| {
            row.as_array()?
                .iter()
                .map(|value| Some(value.as_f64()? as f32))
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::{
        TensorRtBackend, chunk_from_tensorrt, observation_to_tensorrt, parse_tensorrt_backend,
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
        assert_eq!(
            parse_tensorrt_backend("hold").unwrap(),
            TensorRtBackend::Hold
        );
        assert!(matches!(
            parse_tensorrt_backend("http://127.0.0.1:8000/v2/models/vla/infer").unwrap(),
            TensorRtBackend::Http(_)
        ));
    }

    #[test]
    fn rejects_cloud_and_tls() {
        for raw in [
            "https://api.nvidia.com/v2/models/vla/infer",
            "http://10.0.0.8:8000/v2/models/vla/infer",
            "ws://127.0.0.1:8000",
            "http://8.8.8.8:8000/v2/models/vla/infer",
        ] {
            assert!(parse_tensorrt_backend(raw).is_err(), "{raw}");
        }
    }

    #[test]
    fn payload_omits_robot_id_and_deadline() {
        let payload = observation_to_tensorrt(&observation());
        let text = payload.to_string();
        assert_eq!(payload["inputs"][0]["name"], json!("state"));
        assert_eq!(payload["inputs"][1]["name"], json!("video"));
        assert_eq!(payload["inputs"][1]["data"][0], json!("qq=="));
        assert!(payload.get("id").is_none());
        assert!(!text.contains("arm-01"));
        assert!(!text.contains("deadline"));
        assert!(!text.contains("robot_id"));
    }

    #[test]
    fn shaped_outputs_become_chunk_steps() {
        let observation = observation();
        let chunk = chunk_from_tensorrt(
            &observation,
            &json!({
                "outputs": [{
                    "name": "actions",
                    "shape": [2, 2],
                    "datatype": "FP32",
                    "data": [0.1, 0.2, 0.3, 0.4]
                }]
            }),
        )
        .expect("chunk");
        assert_eq!(chunk.robot_id, "arm-01");
        assert_eq!(chunk.in_response_to_sequence, 7);
        assert_eq!(chunk.valid_until, observation.deadline_at);
        assert_eq!(chunk.steps[1].joint_positions, vec![0.3, 0.4]);
    }

    #[test]
    fn nested_action_rows_are_one_step_each() {
        let chunk = chunk_from_tensorrt(
            &observation(),
            &json!({"outputs": [{"name": "action", "data": [[9.0, 8.0]]}]}),
        )
        .unwrap();
        assert_eq!(chunk.steps[0].joint_positions, vec![9.0, 8.0]);
    }

    #[test]
    fn missing_outputs_fail_closed() {
        assert!(chunk_from_tensorrt(&observation(), &json!({})).is_none());
        assert!(chunk_from_tensorrt(&observation(), &json!({"outputs": []})).is_none());
        assert!(
            chunk_from_tensorrt(
                &observation(),
                &json!({"outputs": [{"name": "actions", "data": []}]})
            )
            .is_none()
        );
    }
}
