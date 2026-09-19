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
