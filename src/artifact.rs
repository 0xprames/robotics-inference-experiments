use std::fs::File;
use std::io::Read;
use std::path::Path;

use sha2::{Digest, Sha256};

/// SHA-256 of a local policy artifact, formatted `sha256:<hex>`.
pub fn artifact_digest(path: impl AsRef<Path>) -> Result<String, String> {
    let path = path.as_ref();
    let metadata = std::fs::metadata(path)
        .map_err(|error| format!("could not read policy artifact {}: {error}", path.display()))?;
    if !metadata.is_file() {
        return Err(format!("policy artifact {} is not a file", path.display()));
    }
    let mut file = File::open(path)
        .map_err(|error| format!("could not open policy artifact {}: {error}", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = [0_u8; 65_536];
    loop {
        let read = file.read(&mut buf).map_err(|error| {
            format!("could not hash policy artifact {}: {error}", path.display())
        })?;
        if read == 0 {
            break;
        }
        hasher.update(&buf[..read]);
    }
    Ok(format!("sha256:{:x}", hasher.finalize()))
}

/// Explicit digest, or hash of `--policy-artifact`. If both are set they must match.
pub fn resolve_digest(
    explicit: Option<String>,
    artifact: Option<&Path>,
) -> Result<Option<String>, String> {
    match (explicit, artifact) {
        (Some(digest), None) => Ok(Some(digest)),
        (None, Some(path)) => Ok(Some(artifact_digest(path)?)),
        (Some(digest), Some(path)) => {
            let hashed = artifact_digest(path)?;
            if digest != hashed {
                return Err(format!(
                    "digest {digest} does not match artifact {}: {hashed}",
                    path.display()
                ));
            }
            Ok(Some(digest))
        }
        (None, None) => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use super::{artifact_digest, resolve_digest};
    use std::fs;
    use std::path::PathBuf;

    fn temp_artifact(bytes: &[u8]) -> PathBuf {
        let path = std::env::temp_dir().join(format!(
            "robot-inference-artifact-{}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos(),
            bytes.len()
        ));
        fs::write(&path, bytes).unwrap();
        path
    }

    #[test]
    fn hashes_known_bytes() {
        let path = temp_artifact(b"vla-weights");
        let digest = artifact_digest(&path).unwrap();
        fs::remove_file(&path).ok();
        assert_eq!(
            digest,
            "sha256:ce0e0a73359d5dc3f0d4eb30e282046f7a945aa20885fc8bafcce13404c8d2c4"
        );
    }

    #[test]
    fn explicit_digest_must_match_artifact() {
        let path = temp_artifact(b"vla-weights");
        let hashed = artifact_digest(&path).unwrap();
        assert!(resolve_digest(Some(hashed.clone()), Some(&path)).unwrap() == Some(hashed));
        assert!(resolve_digest(Some("sha256:dead".into()), Some(&path)).is_err());
        fs::remove_file(&path).ok();
    }

    #[test]
    fn missing_artifact_fails_closed() {
        assert!(artifact_digest("/no/such/policy.engine").is_err());
    }
}
