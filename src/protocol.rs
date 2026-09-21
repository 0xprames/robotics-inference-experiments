use base64::Engine;
use base64::engine::general_purpose::STANDARD;
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

/// HTTP JSON types matching `proto/cerebral/robot_inference/v1/control.proto`.
#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Observation {
    pub robot_id: String,
    pub sequence: u64,
    pub captured_at: DateTime<Utc>,
    pub deadline_at: DateTime<Utc>,
    #[serde(default)]
    pub cameras: Vec<CameraFrame>,
    #[serde(default)]
    pub proprioception: Proprioception,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Default)]
#[serde(deny_unknown_fields)]
pub struct CameraFrame {
    #[serde(default)]
    pub camera_id: String,
    #[serde(default)]
    pub jpeg_base64: String,
    #[serde(default)]
    pub width: i32,
    #[serde(default)]
    pub height: i32,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Default)]
#[serde(deny_unknown_fields)]
pub struct Proprioception {
    #[serde(default)]
    pub joint_positions: Vec<f32>,
    #[serde(default)]
    pub joint_velocities: Vec<f32>,
    #[serde(default)]
    pub end_effector_pose: Vec<f32>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ActionChunk {
    pub robot_id: String,
    pub in_response_to_sequence: u64,
    pub valid_until: DateTime<Utc>,
    pub steps: Vec<ActionStep>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct InferRequest {
    pub observations: Vec<Observation>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct InferResponse {
    pub chunks: Vec<ActionChunk>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct ActionStep {
    pub joint_positions: Vec<f32>,
    pub duration_ms: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FrameError {
    TooManyCameras,
    JpegTooLarge,
    JpegInvalid,
}

/// Reject a flood of cameras or a JPEG that would blow the batch window.
pub fn check_frames(
    observation: &Observation,
    max_cameras: usize,
    max_jpeg_bytes: usize,
) -> Result<(), FrameError> {
    if observation.cameras.len() > max_cameras {
        return Err(FrameError::TooManyCameras);
    }
    let max_encoded = max_jpeg_bytes
        .saturating_mul(4)
        .saturating_div(3)
        .saturating_add(8);
    for frame in &observation.cameras {
        if frame.jpeg_base64.len() > max_encoded {
            return Err(FrameError::JpegTooLarge);
        }
        if frame.jpeg_base64.is_empty() {
            continue;
        }
        let bytes = STANDARD
            .decode(&frame.jpeg_base64)
            .map_err(|_| FrameError::JpegInvalid)?;
        if bytes.len() > max_jpeg_bytes {
            return Err(FrameError::JpegTooLarge);
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{CameraFrame, FrameError, Observation, Proprioception, check_frames};
    use chrono::Utc;

    fn observation_with(cameras: Vec<CameraFrame>) -> Observation {
        let now = Utc::now();
        Observation {
            robot_id: "arm-01".into(),
            sequence: 1,
            captured_at: now,
            deadline_at: now + chrono::Duration::seconds(1),
            cameras,
            proprioception: Proprioception::default(),
        }
    }

    #[test]
    fn empty_cameras_are_ok() {
        assert!(check_frames(&observation_with(Vec::new()), 8, 512 * 1024).is_ok());
    }

    #[test]
    fn too_many_cameras_are_rejected() {
        let cameras = (0..3)
            .map(|i| CameraFrame {
                camera_id: format!("cam-{i}"),
                ..CameraFrame::default()
            })
            .collect();
        assert_eq!(
            check_frames(&observation_with(cameras), 2, 1024),
            Err(FrameError::TooManyCameras)
        );
    }

    #[test]
    fn oversized_jpeg_is_rejected() {
        let cameras = vec![CameraFrame {
            camera_id: "wrist".into(),
            jpeg_base64: "A".repeat(64),
            width: 1,
            height: 1,
        }];
        assert_eq!(
            check_frames(&observation_with(cameras), 8, 8),
            Err(FrameError::JpegTooLarge)
        );
    }

    #[test]
    fn invalid_jpeg_base64_is_rejected() {
        let cameras = vec![CameraFrame {
            camera_id: "wrist".into(),
            jpeg_base64: "***".into(),
            width: 1,
            height: 1,
        }];
        assert_eq!(
            check_frames(&observation_with(cameras), 8, 1024),
            Err(FrameError::JpegInvalid)
        );
    }
}
