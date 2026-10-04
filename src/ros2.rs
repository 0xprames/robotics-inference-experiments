use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};

use crate::protocol::{ActionChunk, CameraFrame, Observation, Proprioception};

/// ROS2-shaped beat. The node owns `deadline_ms`; the messages do not.
#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct Ros2Beat {
    pub robot_id: String,
    pub sequence: u64,
    pub deadline_ms: u64,
    /// Previous execution interval. Zero schedules by `deadline_ms` only.
    #[serde(default)]
    pub last_interval_ms: u32,
    pub joint_state: JointState,
    #[serde(default)]
    pub images: Vec<CompressedImage>,
}

#[derive(Clone, Debug, Deserialize, PartialEq, Default)]
#[serde(deny_unknown_fields)]
pub struct JointState {
    #[serde(default)]
    pub header: Header,
    #[serde(default)]
    pub name: Vec<String>,
    #[serde(default)]
    pub position: Vec<f32>,
    #[serde(default)]
    pub velocity: Vec<f32>,
    #[serde(default)]
    pub effort: Vec<f32>,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Default)]
#[serde(deny_unknown_fields)]
pub struct Header {
    #[serde(default)]
    pub stamp: Stamp,
    #[serde(default)]
    pub frame_id: String,
}

#[derive(Clone, Debug, Deserialize, Serialize, PartialEq, Default)]
#[serde(deny_unknown_fields)]
pub struct Stamp {
    #[serde(default)]
    pub sec: i64,
    #[serde(default)]
    pub nanosec: u32,
}

#[derive(Clone, Debug, Deserialize, PartialEq)]
#[serde(deny_unknown_fields)]
pub struct CompressedImage {
    #[serde(default)]
    pub header: Header,
    #[serde(default)]
    pub format: String,
    #[serde(default)]
    pub data: String,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct JointTrajectory {
    pub header: Header,
    pub joint_names: Vec<String>,
    pub points: Vec<JointTrajectoryPoint>,
}

#[derive(Clone, Debug, Serialize, PartialEq)]
pub struct JointTrajectoryPoint {
    pub positions: Vec<f32>,
    pub time_from_start: Stamp,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Ros2Error {
    InvalidBeat,
    ImageUrl,
    ImageFormat,
}

/// Map a ROS2 beat onto our observation. Image URLs and non-JPEG fail closed.
pub fn observation_from_ros2(
    beat: &Ros2Beat,
    now: DateTime<Utc>,
) -> Result<Observation, Ros2Error> {
    if beat.robot_id.is_empty() || beat.joint_state.position.is_empty() {
        return Err(Ros2Error::InvalidBeat);
    }
    let captured_at = captured_at(&beat.joint_state.header.stamp, now)?;
    let deadline_at =
        captured_at + chrono::Duration::milliseconds(beat.deadline_ms.min(i64::MAX as u64) as i64);
    let mut cameras = Vec::with_capacity(beat.images.len());
    for image in &beat.images {
        cameras.push(camera_from_compressed(image)?);
    }
    Ok(Observation {
        robot_id: beat.robot_id.clone(),
        sequence: beat.sequence,
        captured_at,
        deadline_at,
        last_interval_ms: beat.last_interval_ms,
        cameras,
        proprioception: Proprioception {
            joint_positions: beat.joint_state.position.clone(),
            joint_velocities: beat.joint_state.velocity.clone(),
            end_effector_pose: Vec::new(),
        },
    })
}

/// JointTrajectory for the arm. No robot_id — that is not a ROS2 field.
pub fn chunk_to_joint_trajectory(chunk: &ActionChunk, joint_names: &[String]) -> JointTrajectory {
    let names = if joint_names.is_empty() {
        chunk
            .steps
            .first()
            .map(|step| {
                (0..step.joint_positions.len())
                    .map(|index| format!("j{index}"))
                    .collect()
            })
            .unwrap_or_default()
    } else {
        joint_names.to_vec()
    };
    JointTrajectory {
        header: Header {
            stamp: stamp_from(chunk.valid_until),
            frame_id: String::new(),
        },
        joint_names: names,
        points: chunk
            .steps
            .iter()
            .map(|step| JointTrajectoryPoint {
                positions: step.joint_positions.clone(),
                time_from_start: stamp_from_ms(step.duration_ms),
            })
            .collect(),
    }
}

fn camera_from_compressed(image: &CompressedImage) -> Result<CameraFrame, Ros2Error> {
    if image.data.contains("://") {
        return Err(Ros2Error::ImageUrl);
    }
    let format = image.format.to_ascii_lowercase();
    if !format.is_empty() && format != "jpeg" && format != "jpg" {
        return Err(Ros2Error::ImageFormat);
    }
    let camera_id = if image.header.frame_id.is_empty() {
        "cam".into()
    } else {
        image.header.frame_id.clone()
    };
    Ok(CameraFrame {
        camera_id,
        jpeg_base64: image.data.clone(),
        width: 0,
        height: 0,
    })
}

fn captured_at(stamp: &Stamp, now: DateTime<Utc>) -> Result<DateTime<Utc>, Ros2Error> {
    if stamp.sec == 0 && stamp.nanosec == 0 {
        return Ok(now);
    }
    DateTime::from_timestamp(stamp.sec, stamp.nanosec).ok_or(Ros2Error::InvalidBeat)
}

fn stamp_from(time: DateTime<Utc>) -> Stamp {
    Stamp {
        sec: time.timestamp(),
        nanosec: time.timestamp_subsec_nanos(),
    }
}

fn stamp_from_ms(duration_ms: u32) -> Stamp {
    Stamp {
        sec: (duration_ms / 1000) as i64,
        nanosec: (duration_ms % 1000) * 1_000_000,
    }
}

#[cfg(test)]
mod tests {
    use super::{
        CompressedImage, Header, JointState, Ros2Beat, Ros2Error, Stamp, chunk_to_joint_trajectory,
        observation_from_ros2,
    };
    use crate::policy::hold_chunk;
    use chrono::{Duration, Utc};

    fn beat() -> Ros2Beat {
        Ros2Beat {
            robot_id: "arm-01".into(),
            sequence: 3,
            deadline_ms: 80,
            last_interval_ms: 0,
            joint_state: JointState {
                position: vec![0.2, -0.4],
                name: vec!["j0".into(), "j1".into()],
                ..JointState::default()
            },
            images: Vec::new(),
        }
    }

    #[test]
    fn maps_joints_and_deadline() {
        let now = Utc::now();
        let observation = observation_from_ros2(&beat(), now).unwrap();
        assert_eq!(observation.robot_id, "arm-01");
        assert_eq!(observation.sequence, 3);
        assert_eq!(observation.proprioception.joint_positions, vec![0.2, -0.4]);
        assert_eq!(observation.deadline_at, now + Duration::milliseconds(80));
        assert_eq!(observation.last_interval_ms, 0);
        assert!(observation.cameras.is_empty());
    }

    #[test]
    fn maps_last_interval() {
        let mut beat = beat();
        beat.last_interval_ms = 40;
        let observation = observation_from_ros2(&beat, Utc::now()).unwrap();
        assert_eq!(observation.last_interval_ms, 40);
    }

    #[test]
    fn empty_joints_fail_closed() {
        let mut beat = beat();
        beat.joint_state.position.clear();
        assert_eq!(
            observation_from_ros2(&beat, Utc::now()).unwrap_err(),
            Ros2Error::InvalidBeat
        );
    }

    #[test]
    fn image_url_fails_closed() {
        let mut beat = beat();
        beat.images.push(CompressedImage {
            header: Header {
                frame_id: "wrist".into(),
                stamp: Stamp::default(),
            },
            format: "jpeg".into(),
            data: "https://cdn.example/cam.jpg".into(),
        });
        assert_eq!(
            observation_from_ros2(&beat, Utc::now()).unwrap_err(),
            Ros2Error::ImageUrl
        );
    }

    #[test]
    fn png_fails_closed() {
        let mut beat = beat();
        beat.images.push(CompressedImage {
            header: Header::default(),
            format: "png".into(),
            data: "aaa".into(),
        });
        assert_eq!(
            observation_from_ros2(&beat, Utc::now()).unwrap_err(),
            Ros2Error::ImageFormat
        );
    }

    #[test]
    fn trajectory_has_no_robot_id() {
        let observation = observation_from_ros2(&beat(), Utc::now()).unwrap();
        let chunk = hold_chunk(&observation);
        let trajectory = chunk_to_joint_trajectory(&chunk, &beat().joint_state.name);
        let value = serde_json::to_value(&trajectory).unwrap();
        assert!(value.get("robot_id").is_none());
        assert_eq!(trajectory.joint_names, vec!["j0", "j1"]);
        assert_eq!(trajectory.points[0].positions, vec![0.2, -0.4]);
        assert_eq!(trajectory.points[0].time_from_start.nanosec, 50_000_000);
        assert!(!value.to_string().contains("arm-01"));
    }

    #[test]
    fn unknown_field_is_rejected() {
        assert!(
            serde_json::from_value::<Ros2Beat>(serde_json::json!({
                "robot_id": "arm-01",
                "sequence": 1,
                "deadline_ms": 40,
                "joint_state": { "position": [0.1] },
                "upstream": "https://hosted-policy.example"
            }))
            .is_err()
        );
    }
}
