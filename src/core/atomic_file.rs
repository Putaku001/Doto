//! Same-directory publication for graph and laboratory files.
use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::Path;

/// Own only a temporary file created by this call. An existing name might be
/// another writer's file or a hard link to data outside the workspace.
pub(super) struct StagedFile<'a> {
    path: &'a Path,
    published: bool,
}

impl<'a> StagedFile<'a> {
    pub(super) fn write(path: &'a Path, bytes: &[u8]) -> io::Result<Self> {
        let mut file = OpenOptions::new().write(true).create_new(true).open(path)?;
        let pending = Self {
            path,
            published: false,
        };
        let result = file.write_all(bytes).and_then(|_| file.sync_all());
        drop(file);
        result?;
        Ok(pending)
    }

    pub(super) fn publish(mut self, destination: &Path) -> io::Result<()> {
        // rename replaces the directory entry in one operation on NTFS and POSIX.
        // On failure the previous destination must remain available.
        fs::rename(self.path, destination)?;
        self.published = true;
        Ok(())
    }
}

impl Drop for StagedFile<'_> {
    fn drop(&mut self) {
        if !self.published {
            let _ = fs::remove_file(self.path);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn failed_publish_keeps_previous_destination_and_exclusive_owner() {
        let dir = std::env::temp_dir().join(format!("doto-atomic-{}", rand::random::<u64>()));
        fs::create_dir(&dir).unwrap();
        let dst = dir.join("graph.jsonl");
        let tmp = dir.join("graph.jsonl.tmp");
        fs::write(&dst, b"old").unwrap();
        let pending = StagedFile::write(&tmp, b"new").unwrap();
        assert!(
            matches!(StagedFile::write(&tmp, b"other"), Err(e) if e.kind() == io::ErrorKind::AlreadyExists)
        );
        assert_eq!(fs::read(&tmp).unwrap(), b"new");
        // Simulate a failed rename without relying on permissions or platform semantics.
        fs::remove_file(&tmp).unwrap();
        assert!(pending.publish(&dst).is_err());
        assert_eq!(fs::read(&dst).unwrap(), b"old");
        StagedFile::write(&tmp, b"new")
            .unwrap()
            .publish(&dst)
            .unwrap();
        assert_eq!(fs::read(&dst).unwrap(), b"new");
        assert!(!tmp.exists());
        fs::remove_dir_all(dir).unwrap();
    }
}
