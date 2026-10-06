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
    pub last_interval_ms: u32,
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JointError {
    TooMany,
    NonFinite,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RobotIdError {
    Empty,
    TooLong,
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

fn check_vec(values: &[f32], max_joints: usize) -> Result<(), JointError> {
    if values.len() > max_joints {
        return Err(JointError::TooMany);
    }
    if values.iter().any(|value| !value.is_finite()) {
        return Err(JointError::NonFinite);
    }
    Ok(())
}

/// Reject a flood of joints or a NaN/Inf that would command the servo.
pub fn check_joints(observation: &Observation, max_joints: usize) -> Result<(), JointError> {
    check_vec(&observation.proprioception.joint_positions, max_joints)?;
    check_vec(&observation.proprioception.joint_velocities, max_joints)?;
    check_vec(&observation.proprioception.end_effector_pose, max_joints)
}

/// Drop a sidecar chunk that is too long, too wide, or not a real number.
pub fn check_chunk(
    chunk: &ActionChunk,
    max_joints: usize,
    max_steps: usize,
) -> Result<(), JointError> {
    if chunk.steps.len() > max_steps {
        return Err(JointError::TooMany);
    }
    for step in &chunk.steps {
        check_vec(&step.joint_positions, max_joints)?;
    }
    Ok(())
}

/// Reject an empty or over-long robot_id so it cannot occupy a GPU slot.
pub fn check_robot_id(robot_id: &str, max_bytes: usize) -> Result<(), RobotIdError> {
    if robot_id.trim().is_empty() {
        return Err(RobotIdError::Empty);
    }
    if robot_id.len() > max_bytes {
        return Err(RobotIdError::TooLong);
    }
    Ok(())
}

/// Sum of step durations on an applied chunk. Saturates at `u32::MAX`.
pub fn executed_interval_ms(chunk: &ActionChunk) -> u32 {
    chunk.steps.iter().fold(0u32, |total, step| {
        total.saturating_add(step.duration_ms)
    })
}

/// When the arm next needs a chunk. Zero `last_interval_ms` is `deadline_at`.
pub fn need_by(observation: &Observation) -> DateTime<Utc> {
    if observation.last_interval_ms == 0 {
        return observation.deadline_at;
    }
    let from_interval = observation
        .captured_at
        .checked_add_signed(chrono::Duration::milliseconds(i64::from(
            observation.last_interval_ms,
        )))
        .unwrap_or(observation.deadline_at);
    from_interval.min(observation.deadline_at)
}

#[cfg(test)]
mod tests {
    use super::{
        ActionChunk, ActionStep, CameraFrame, FrameError, JointError, Observation, Proprioception,
        RobotIdError, check_chunk, check_frames, check_joints, check_robot_id,
        executed_interval_ms, need_by,
    };
    use chrono::Utc;

    fn observation_with(cameras: Vec<CameraFrame>) -> Observation {
        let now = Utc::now();
        Observation {
            robot_id: "arm-01".into(),
            sequence: 1,
            captured_at: now,
            deadline_at: now + chrono::Duration::seconds(1),
            last_interval_ms: 0,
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

    #[test]
    fn empty_joints_are_ok() {
        assert!(check_joints(&observation_with(Vec::new()), 32).is_ok());
    }

    #[test]
    fn too_many_joints_are_rejected() {
        let mut observation = observation_with(Vec::new());
        observation.proprioception.joint_positions = vec![0.1, 0.2, 0.3];
        assert_eq!(check_joints(&observation, 2), Err(JointError::TooMany));
    }

    #[test]
    fn non_finite_joints_are_rejected() {
        let mut observation = observation_with(Vec::new());
        observation.proprioception.joint_positions = vec![1.0, f32::NAN];
        assert_eq!(check_joints(&observation, 32), Err(JointError::NonFinite));
        observation.proprioception.joint_positions = vec![f32::INFINITY];
        assert_eq!(check_joints(&observation, 32), Err(JointError::NonFinite));
    }

    #[test]
    fn non_finite_chunk_is_rejected() {
        let chunk = ActionChunk {
            robot_id: "arm-01".into(),
            in_response_to_sequence: 1,
            valid_until: Utc::now(),
            steps: vec![ActionStep {
                joint_positions: vec![f32::NAN],
                duration_ms: 50,
            }],
        };
        assert_eq!(check_chunk(&chunk, 32, 16), Err(JointError::NonFinite));
    }

    #[test]
    fn executed_interval_sums_steps() {
        let chunk = ActionChunk {
            robot_id: "arm-01".into(),
            in_response_to_sequence: 1,
            valid_until: Utc::now(),
            steps: vec![
                ActionStep {
                    joint_positions: vec![0.1],
                    duration_ms: 50,
                },
                ActionStep {
                    joint_positions: vec![0.2],
                    duration_ms: 20,
                },
            ],
        };
        assert_eq!(executed_interval_ms(&chunk), 70);
        let mut overflow = chunk;
        overflow.steps[0].duration_ms = u32::MAX;
        assert_eq!(executed_interval_ms(&overflow), u32::MAX);
    }

    #[test]
    fn zero_interval_is_the_deadline() {
        let observation = observation_with(Vec::new());
        assert_eq!(need_by(&observation), observation.deadline_at);
    }

    #[test]
    fn interval_pulls_need_before_the_deadline() {
        let mut observation = observation_with(Vec::new());
        observation.last_interval_ms = 20;
        assert_eq!(
            need_by(&observation),
            observation.captured_at + chrono::Duration::milliseconds(20)
        );
    }

    #[test]
    fn interval_cannot_outlive_the_deadline() {
        let mut observation = observation_with(Vec::new());
        observation.last_interval_ms = 5_000;
        assert_eq!(need_by(&observation), observation.deadline_at);
    }

    #[test]
    fn empty_robot_id_is_rejected() {
        assert_eq!(check_robot_id("", 64), Err(RobotIdError::Empty));
        assert_eq!(check_robot_id("   ", 64), Err(RobotIdError::Empty));
        assert!(check_robot_id("arm-01", 64).is_ok());
    }

    #[test]
    fn overlong_robot_id_is_rejected() {
        assert_eq!(
            check_robot_id("arm-overflow", 8),
            Err(RobotIdError::TooLong)
        );
        assert!(check_robot_id("arm-01", 8).is_ok());
    }
}
