//! Files a measurement opened, handed to the loader as the same open file.
//!
//! A model's identity is the hash of the bytes the loader reads. Hashing a path and then opening
//! the path leaves a gap in which the path can name other bytes. `Pinned::open` closes it: the
//! file is opened once, stamped from that descriptor, and registered under its path. `open` and
//! `read` return that descriptor for as long as the pin lives, and refuse it if the file has
//! changed since it was stamped. A path that was never pinned opens as any other file.
//!
//! On a network or FUSE filesystem a second read can return other bytes than the first, with
//! the same attributes. A file there is read once, into memory, and every reader gets that
//! buffer; one too large to hold, or one a loader would map, is refused.

use std::collections::HashMap;
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::{Arc, LazyLock, Mutex, OnceLock, Weak};
use std::time::UNIX_EPOCH;

use hanzo_ml::resident::FileId;

/// The largest file read into memory from a filesystem whose reads cannot be trusted twice.
const HELD_LIMIT: u64 = 1 << 30;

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

impl Stamp {
    /// The key weights of this file are shared under when its content is not known: the inode,
    /// the length, and the modification and change times together, so a rewrite in place with
    /// the modification time restored is another key.
    fn resident(&self) -> FileId {
        let ctime = u64::try_from(self.ctime_ns).unwrap_or(0);
        FileId {
            dev: self.dev,
            ino: self.ino,
            size: self.len,
            mtime_ns: (u128::from(ctime) << 64) | u128::from(self.mtime_ns as u64),
        }
    }
}

/// A file opened once for measurement.
#[derive(Debug)]
pub struct Pinned {
    path: PathBuf,
    file: File,
    stamp: Stamp,
    /// The whole file, when it is on a filesystem whose reads cannot be trusted twice.
    held: Option<Arc<Vec<u8>>>,
    /// The SHA-256 of the bytes, once they are measured.
    digest: OnceLock<[u8; 32]>,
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
        let held = match untrusted(&file, path)? {
            Some(fs) => Some(Arc::new(hold(&file, path, stamp.len, fs)?)),
            None => None,
        };
        let pinned = Arc::new(Self {
            path: path.to_path_buf(),
            file,
            stamp,
            held,
            digest: OnceLock::new(),
        });
        let mut pins = PINS.lock().expect("pin registry");
        pins.retain(|_, w| w.strong_count() > 0);
        pins.insert(path.to_path_buf(), Arc::downgrade(&pinned));
        Ok(pinned)
    }

    /// Whether the descriptor still shows the file as it was stamped.
    pub fn unmodified(&self) -> io::Result<()> {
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
        if self.held.is_some() {
            return Err(io::Error::other(format!(
                "{} is on a network or FUSE filesystem and cannot be mapped; copy it to a local disk",
                self.path.display()
            )));
        }
        self.unmodified()?;
        let mut file = self.file.try_clone()?;
        file.seek(SeekFrom::Start(0))?;
        Ok(file)
    }

    /// The pinned file read from its start at a position of its own.
    pub fn reader(&self) -> io::Result<Reader> {
        self.unmodified()?;
        let source = match &self.held {
            Some(bytes) => Source::Held(bytes.clone()),
            None => Source::File(self.file.try_clone()?),
        };
        Ok(Reader { source, pos: 0 })
    }

    /// Whether the file is on a filesystem whose reads cannot be trusted twice, so that it was
    /// read into memory and cannot be mapped.
    pub fn is_held(&self) -> bool {
        self.held.is_some()
    }

    /// Record the SHA-256 of the bytes that were measured. The first digest stands.
    pub fn set_digest(&self, digest: [u8; 32]) {
        let _ = self.digest.set(digest);
    }

    /// The key this file's weights are shared under between co-loaded models on a device: its
    /// measured SHA-256 and length when it was measured, else its inode, length, modification
    /// and change times. A rewrite in place is another key either way.
    pub fn resident(&self) -> FileId {
        match self.digest.get() {
            Some(d) => FileId {
                dev: u64::from_le_bytes(d[0..8].try_into().expect("8 bytes")),
                ino: u64::from_le_bytes(d[8..16].try_into().expect("8 bytes")),
                size: self.stamp.len,
                mtime_ns: u128::from_le_bytes(d[16..32].try_into().expect("16 bytes")),
            },
            None => self.stamp.resident(),
        }
    }
}

/// Where a reader's bytes come from.
enum Source {
    File(File),
    Held(Arc<Vec<u8>>),
}

/// A file read at a position of its own, so readers of one pinned file never move each other.
pub struct Reader {
    source: Source,
    pos: u64,
}

impl Reader {
    fn len(&self) -> io::Result<u64> {
        match &self.source {
            Source::File(f) => Ok(f.metadata()?.len()),
            Source::Held(b) => Ok(b.len() as u64),
        }
    }
}

impl Read for Reader {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = match &self.source {
            Source::Held(bytes) => {
                let start = usize::try_from(self.pos)
                    .unwrap_or(usize::MAX)
                    .min(bytes.len());
                let n = buf.len().min(bytes.len() - start);
                buf[..n].copy_from_slice(&bytes[start..start + n]);
                n
            }
            #[cfg(unix)]
            Source::File(f) => std::os::unix::fs::FileExt::read_at(f, buf, self.pos)?,
            #[cfg(windows)]
            Source::File(f) => std::os::windows::fs::FileExt::seek_read(f, buf, self.pos)?,
        };
        self.pos += n as u64;
        Ok(n)
    }
}

impl Seek for Reader {
    fn seek(&mut self, to: SeekFrom) -> io::Result<u64> {
        let pos = match to {
            SeekFrom::Start(n) => Some(n),
            SeekFrom::Current(d) => self.pos.checked_add_signed(d),
            SeekFrom::End(d) => self.len()?.checked_add_signed(d),
        };
        self.pos = pos.ok_or_else(|| io::Error::other("seek before the start of the file"))?;
        Ok(self.pos)
    }
}

/// The name of the filesystem `file` is on when a read of it cannot be trusted twice: a network
/// or FUSE filesystem (NFS, SMB, 9p, virtiofs, sshfs, ...) can answer the next read from other
/// bytes with the same attributes. `None` on a local one.
#[cfg(target_os = "linux")]
fn untrusted(file: &File, _: &Path) -> io::Result<Option<&'static str>> {
    use std::os::fd::AsRawFd;
    // SAFETY: `buf` is a plain struct that `fstatfs` fills for the open descriptor.
    let mut buf: libc::statfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::fstatfs(file.as_raw_fd(), &mut buf) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(match buf.f_type as u32 {
        0x6969 => Some("nfs"),
        0x517B => Some("smb"),
        0xFF53_4D42 | 0xFE53_4D42 => Some("cifs"),
        0x6573_5546 => Some("fuse or virtiofs"),
        0x0102_1997 => Some("9p"),
        0x00C3_6400 => Some("ceph"),
        0x5346_414F => Some("afs"),
        0x7375_7245 => Some("coda"),
        0x564C => Some("ncp"),
        0x0BD0_0BD0 => Some("lustre"),
        0x0116_1970 => Some("gfs2"),
        0x7461_636F => Some("ocfs2"),
        0x4750_4653 => Some("gpfs"),
        0x786F_4256 | 0xBACB_ACBC => Some("hypervisor shared folder"),
        _ => None,
    })
}

#[cfg(all(unix, not(target_os = "linux")))]
fn untrusted(file: &File, _: &Path) -> io::Result<Option<&'static str>> {
    use std::os::fd::AsRawFd;
    // SAFETY: `buf` is a plain struct that `fstatfs` fills for the open descriptor.
    let mut buf: libc::statfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::fstatfs(file.as_raw_fd(), &mut buf) } != 0 {
        return Err(io::Error::last_os_error());
    }
    const MNT_LOCAL: u64 = 0x1000;
    Ok((u64::from(buf.f_flags) & MNT_LOCAL == 0).then_some("a non-local mount"))
}

#[cfg(windows)]
fn untrusted(_: &File, path: &Path) -> io::Result<Option<&'static str>> {
    let p = path.to_string_lossy();
    Ok((p.starts_with(r"\\") && !p.starts_with(r"\\?\")).then_some("a network share"))
}

/// Read all of `file` into memory, refusing one larger than `HELD_LIMIT`.
fn hold(file: &File, path: &Path, len: u64, fs: &str) -> io::Result<Vec<u8>> {
    if len > HELD_LIMIT {
        return Err(io::Error::other(format!(
            "{} is {len} bytes on {fs}, where a second read can return other bytes than the \
             first, and more than the {HELD_LIMIT} that can be held; copy it to a local disk",
            path.display()
        )));
    }
    let mut bytes = Vec::with_capacity(len as usize);
    let mut file = file.try_clone()?;
    file.seek(SeekFrom::Start(0))?;
    file.take(HELD_LIMIT + 1).read_to_end(&mut bytes)?;
    if bytes.len() as u64 != len {
        return Err(changed(path, "while it was read"));
    }
    Ok(bytes)
}

fn changed(path: &Path, when: &str) -> io::Error {
    io::Error::other(format!("{} changed {when}", path.display()))
}

/// The pin of `path`, while one lives.
pub fn pin(path: &Path) -> Option<Arc<Pinned>> {
    PINS.lock()
        .expect("pin registry")
        .get(path)
        .and_then(Weak::upgrade)
}

/// Open `path` for a loader that maps it or reads it from the start: the file that was measured
/// when `path` is pinned, else the path.
pub fn open(path: &Path) -> io::Result<File> {
    Ok(open_pinned(path)?.0)
}

/// [`open`], with the pin the file came from when there is one.
pub fn open_pinned(path: &Path) -> io::Result<(File, Option<Arc<Pinned>>)> {
    match pin(path) {
        Some(p) => Ok((p.file()?, Some(p))),
        None => Ok((File::open(path)?, None)),
    }
}

/// The key weights of `path` are shared under between co-loaded models on a device: that of its
/// pin, else of the file now at the path. Refused when a pinned file has been modified.
pub fn resident(path: &Path) -> io::Result<Option<FileId>> {
    if let Some(p) = pin(path) {
        p.unmodified()?;
        return Ok(Some(p.resident()));
    }
    Ok(Stamp::of(&File::open(path)?.metadata()?)
        .ok()
        .map(|s| s.resident()))
}

/// The key weights of an open file are shared under: that of its pin, else of the file itself.
pub fn resident_of(pin: Option<&Pinned>, file: &File) -> Option<FileId> {
    match pin {
        Some(p) => Some(p.resident()),
        None => Stamp::of(&file.metadata().ok()?).ok().map(|s| s.resident()),
    }
}

/// Read `path` from its start at a position of its own: the file that was measured when `path`
/// is pinned, else the path.
pub fn reader(path: &Path) -> io::Result<Reader> {
    match pin(path) {
        Some(p) => p.reader(),
        None => Ok(Reader {
            source: Source::File(File::open(path)?),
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

/// Read all of `path` as UTF-8 text through `reader`.
pub fn read_to_string(path: &Path) -> io::Result<String> {
    String::from_utf8(read(path)?).map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e))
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

    #[cfg(unix)]
    #[test]
    fn a_directory_swapped_to_other_bytes_and_back_never_serves_the_other_bytes() {
        let root = scratch("link", b"unused").parent().unwrap().to_path_buf();
        let (a, b) = (root.join("a"), root.join("b"));
        std::fs::create_dir_all(&a).unwrap();
        std::fs::create_dir_all(&b).unwrap();
        std::fs::write(a.join("file.bin"), b"measured").unwrap();
        std::fs::write(b.join("file.bin"), b"swapped!").unwrap();
        let link = root.join("link");
        let _ = std::fs::remove_file(&link);
        std::os::unix::fs::symlink(&a, &link).unwrap();
        let path = link.join("file.bin");
        let pin = Pinned::open(&path).unwrap();

        std::fs::remove_file(&link).unwrap();
        std::os::unix::fs::symlink(&b, &link).unwrap();
        assert_eq!(
            read(&path).unwrap(),
            b"measured",
            "while the link names the other"
        );
        assert!(
            pin.check().is_err(),
            "the path no longer names what was measured"
        );

        std::fs::remove_file(&link).unwrap();
        std::os::unix::fs::symlink(&a, &link).unwrap();
        assert_eq!(read(&path).unwrap(), b"measured", "after the link is back");
        pin.check().unwrap();
    }

    #[test]
    fn weights_are_shared_under_the_bytes_that_were_measured() {
        let path = scratch("resident", b"original");
        let first = Pinned::open(&path).unwrap();
        let unmeasured = first.resident();
        first.set_digest([1; 32]);
        let measured = first.resident();
        assert_ne!(measured, unmeasured);
        assert_eq!(measured.size, 8);
        let mtime = std::fs::metadata(&path).unwrap().modified().unwrap();
        settle();
        let mut f = std::fs::OpenOptions::new().write(true).open(&path).unwrap();
        f.write_all(b"modified").unwrap();
        f.set_modified(mtime).unwrap();
        drop(f);
        drop(first);

        let second = Pinned::open(&path).unwrap();
        assert_ne!(
            second.resident(),
            unmeasured,
            "the change time is part of the key of a file whose bytes are not known"
        );
        second.set_digest([2; 32]);
        assert_ne!(second.resident(), measured, "another digest is another key");
        assert_eq!(second.resident().size, 8, "the length did not move");
    }

    #[test]
    fn a_file_held_in_memory_is_read_from_memory_and_never_mapped() {
        let path = scratch("held", b"on a share");
        let pin = Pinned {
            path: path.clone(),
            file: File::open(&path).unwrap(),
            stamp: Stamp::of(&std::fs::metadata(&path).unwrap()).unwrap(),
            held: Some(Arc::new(b"on a share".to_vec())),
            digest: OnceLock::new(),
        };
        assert!(pin.is_held());
        assert!(
            pin.file().is_err(),
            "a mapping would fault in bytes the share can change"
        );
        let mut text = String::new();
        let mut reader = pin.reader().unwrap();
        reader.read_to_string(&mut text).unwrap();
        assert_eq!(text, "on a share");
        reader.seek(SeekFrom::Start(3)).unwrap();
        let mut tail = String::new();
        reader.read_to_string(&mut tail).unwrap();
        assert_eq!(tail, "a share");
        assert_eq!(reader.seek(SeekFrom::End(-5)).unwrap(), 5);
    }

    #[test]
    fn a_file_on_a_local_disk_is_not_held() {
        let path = scratch("local", b"local");
        let file = File::open(&path).unwrap();
        assert_eq!(untrusted(&file, &path).unwrap(), None);
        assert!(!Pinned::open(&path).unwrap().is_held());
    }

    #[test]
    fn a_pin_that_is_dropped_stops_serving() {
        let path = scratch("drop", b"one");
        drop(Pinned::open(&path).unwrap());
        std::fs::write(&path, b"two").unwrap();
        assert_eq!(read(&path).unwrap(), b"two");
    }
}
