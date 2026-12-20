//! Files a measurement opened, handed to the loader as the same open file.
//!
//! A model's identity is the hash of the bytes the loader reads. Hashing a path and then opening
//! the path leaves a gap in which the path can name other bytes. `Pinned::open` closes it: the
//! file is opened once, stamped from that descriptor, and registered under its path. `open` and
//! `read` return that descriptor for as long as the pin lives, and refuse it if the file has
//! changed since it was stamped. A path that was never pinned opens as any other file.

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex, Weak};
use std::time::UNIX_EPOCH;

/// What a file was when it was stamped. The change time cannot be set from user space, so a file
/// rewritten in place with its modification time restored still differs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stamp {
    len: u64,
    mtime_ns: u128,
    ctime_ns: i128,
    dev: u64,
    ino: u64,
}

impl Stamp {
    fn of(meta: &std::fs::Metadata) -> io::Result<Self> {
        let mtime_ns = meta
            .modified()?
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            Ok(Self {
                len: meta.len(),
                mtime_ns,
                ctime_ns: i128::from(meta.ctime()) * 1_000_000_000 + i128::from(meta.ctime_nsec()),
                dev: meta.dev(),
                ino: meta.ino(),
            })
        }
        #[cfg(not(unix))]
        Ok(Self {
            len: meta.len(),
            mtime_ns,
            ctime_ns: 0,
            dev: 0,
            ino: 0,
        })
    }
}

/// A file opened once for measurement.
#[derive(Debug)]
pub struct Pinned {
    path: PathBuf,
    file: File,
    stamp: Stamp,
}

static PINS: LazyLock<Mutex<HashMap<PathBuf, Weak<Pinned>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

impl Pinned {
    /// Open `path`, stamp it from the descriptor, and register it for `open` and `read`. Fails
    /// when the path does not name the file that was opened.
    pub fn open(path: &Path) -> io::Result<Arc<Self>> {
        let mut options = std::fs::OpenOptions::new();
        options.read(true);
        // Deny writers while the pin lives; a read-only open by anyone else is unaffected.
        #[cfg(windows)]
        std::os::windows::fs::OpenOptionsExt::share_mode(&mut options, 1);
        let file = options.open(path)?;
        let stamp = Stamp::of(&file.metadata()?)?;
        if Stamp::of(&std::fs::metadata(path)?)? != stamp {
            return Err(changed(path, "while it was opened"));
        }
        let pinned = Arc::new(Self {
            path: path.to_path_buf(),
            file,
            stamp,
        });
        let mut pins = PINS.lock().expect("pin registry");
        pins.retain(|_, w| w.strong_count() > 0);
        pins.insert(path.to_path_buf(), Arc::downgrade(&pinned));
        Ok(pinned)
    }

    fn unmodified(&self) -> io::Result<()> {
        if Stamp::of(&self.file.metadata()?)? != self.stamp {
            return Err(changed(&self.path, "after it was measured"));
        }
        Ok(())
    }

    /// Whether the descriptor and the path both still show the file as it was stamped: a loader
    /// that read the path, not the descriptor, read these bytes only if this holds.
    pub fn check(&self) -> io::Result<()> {
        self.unmodified()?;
        if Stamp::of(&std::fs::metadata(&self.path)?)? != self.stamp {
            return Err(changed(&self.path, "after it was measured"));
        }
        Ok(())
    }

    /// The pinned file for a loader that maps it or reads it from the start; refused if it was
    /// modified since it was stamped. The path may have been pointed elsewhere since: the
    /// descriptor is what was measured.
    pub fn file(&self) -> io::Result<File> {
        self.unmodified()?;
        let mut file = self.file.try_clone()?;
        file.seek(SeekFrom::Start(0))?;
        Ok(file)
    }

    /// The pinned file read from its start at a position of its own.
    pub fn reader(&self) -> io::Result<Reader> {
        self.unmodified()?;
        Ok(Reader {
            file: self.file.try_clone()?,
            pos: 0,
        })
    }
}

/// A file read at a position of its own, so readers of one pinned file never move each other.
pub struct Reader {
    file: File,
    pos: u64,
}

impl Read for Reader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        #[cfg(unix)]
        let n = std::os::unix::fs::FileExt::read_at(&self.file, buf, self.pos)?;
        #[cfg(windows)]
        let n = std::os::windows::fs::FileExt::seek_read(&self.file, buf, self.pos)?;
        self.pos += n as u64;
        Ok(n)
    }
}

fn changed(path: &Path, when: &str) -> io::Error {
    io::Error::other(format!("{} changed {when}", path.display()))
}

fn pinned(path: &Path) -> Option<Arc<Pinned>> {
    PINS.lock()
        .expect("pin registry")
        .get(path)
        .and_then(Weak::upgrade)
}

/// Open `path` for a loader that maps it or reads it from the start: the file that was measured
/// when `path` is pinned, else the path.
pub fn open(path: &Path) -> io::Result<File> {
    match pinned(path) {
        Some(p) => p.file(),
        None => File::open(path),
    }
}

/// Read `path` from its start at a position of its own: the file that was measured when `path`
/// is pinned, else the path.
pub fn reader(path: &Path) -> io::Result<Reader> {
    match pinned(path) {
        Some(p) => p.reader(),
        None => Ok(Reader {
            file: File::open(path)?,
            pos: 0,
        }),
    }
}

/// Read all of `path` through `reader`.
pub fn read(path: &Path) -> io::Result<Vec<u8>> {
    let mut bytes = Vec::new();
    reader(path)?.read_to_end(&mut bytes)?;
    Ok(bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn scratch(name: &str, bytes: &[u8]) -> PathBuf {
        let dir = std::env::temp_dir().join(format!("pinned-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let path = dir.join("file.bin");
        std::fs::write(&path, bytes).unwrap();
        path
    }

    fn settle() {
        std::thread::sleep(std::time::Duration::from_millis(30));
    }

    #[test]
    fn an_unpinned_path_opens_as_a_file() {
        let path = scratch("unpinned", b"abc");
        assert_eq!(read(&path).unwrap(), b"abc");
    }

    #[test]
    fn a_loader_never_gets_the_bytes_a_swapped_path_names() {
        let path = scratch("swap", b"measured");
        let pin = Pinned::open(&path).unwrap();
        let aside = path.with_extension("aside");
        std::fs::rename(&path, &aside).unwrap();
        std::fs::write(&path, b"swapped!").unwrap();
        if let Ok(bytes) = read(&path) {
            assert_eq!(
                bytes, b"measured",
                "the loader never gets the swapped bytes"
            );
        }
        assert!(
            pin.check().is_err(),
            "the path no longer names the measured file"
        );
    }

    #[test]
    fn a_rewrite_in_place_with_the_modification_time_restored_is_caught() {
        let path = scratch("rewrite", b"original");
        let pin = Pinned::open(&path).unwrap();
        pin.check().unwrap();
        let mtime = std::fs::metadata(&path).unwrap().modified().unwrap();
        settle();
        let mut f = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        f.write_all(b"modified").unwrap();
        f.set_modified(mtime).unwrap();
        drop(f);
        assert!(pin.check().is_err());
        assert!(read(&path).is_err());
    }

    #[test]
    fn a_pin_that_is_dropped_stops_serving() {
        let path = scratch("drop", b"one");
        drop(Pinned::open(&path).unwrap());
        std::fs::write(&path, b"two").unwrap();
        assert_eq!(read(&path).unwrap(), b"two");
    }
}
