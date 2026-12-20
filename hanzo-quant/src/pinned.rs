//! Files a measurement opened, handed to the loader as the same open file.
//!
//! A model's identity is the hash of the bytes the loader reads. Hashing a path and then opening
//! the path leaves a gap in which the path can name other bytes. `Pinned::open` closes it: the
//! file is opened once, from a directory opened once (`Dir`), stamped from that descriptor, and
//! registered under its load and its path. `open` and `read` return that descriptor for as long
//! as the pin lives, and refuse it if the file has changed since it was stamped. A path that no
//! load pinned opens as any other file.
//!
//! A load is one measurement (`Load`). Its reader enters it (`Load::enter`) and finds only its own
//! pins, so a second load of the same path never takes the first one's file. A reader that has
//! entered no load finds the pin of a path when exactly one live load pinned it, and is refused
//! when several did.
//!
//! On a filesystem that is not on the list of local ones a second read can return other bytes
//! than the first, with the same attributes. A file there is read once, into memory, and every
//! reader gets that buffer; one too large to hold, or one a loader would map, is refused.

use std::cell::Cell;
use std::collections::HashMap;
use std::ffi::{OsStr, OsString};
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::marker::PhantomData;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, OnceLock, Weak};

use hanzo_ml::resident::FileId;

/// The largest file read into memory from a filesystem whose reads cannot be trusted twice.
const HELD_LIMIT: u64 = 1 << 30;

/// One measurement of a model, and the loader that reads what it measured.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Load(u64);

static LOADS: AtomicU64 = AtomicU64::new(1);

thread_local! {
    static CURRENT: Cell<Option<Load>> = const { Cell::new(None) };
}

impl Default for Load {
    fn default() -> Self {
        Self::new()
    }
}

impl Load {
    pub fn new() -> Self {
        Self(LOADS.fetch_add(1, Ordering::Relaxed))
    }

    /// Reads on this thread find this load's pins until the guard drops.
    pub fn enter(self) -> Scope {
        Scope {
            prev: CURRENT.with(|c| c.replace(Some(self))),
            _thread: PhantomData,
        }
    }
}

/// The load this thread has entered, for work it hands to another thread.
pub fn current() -> Option<Load> {
    CURRENT.with(Cell::get)
}

/// The load the reads on this thread belong to. Restores the previous one when dropped.
pub struct Scope {
    prev: Option<Load>,
    _thread: PhantomData<*const ()>,
}

impl Drop for Scope {
    fn drop(&mut self) {
        CURRENT.with(|c| c.set(self.prev));
    }
}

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
        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            Ok(Self::unix(
                meta.size(),
                (meta.mtime(), meta.mtime_nsec()),
                (meta.ctime(), meta.ctime_nsec()),
                meta.dev(),
                meta.ino(),
            ))
        }
        #[cfg(not(unix))]
        {
            use std::time::UNIX_EPOCH;
            Ok(Self {
                len: meta.len(),
                mtime_ns: meta
                    .modified()?
                    .duration_since(UNIX_EPOCH)
                    .map(|d| d.as_nanos())
                    .unwrap_or(0),
                ctime_ns: 0,
                dev: 0,
                ino: 0,
            })
        }
    }

    #[cfg(unix)]
    fn unix(len: u64, mtime: (i64, i64), ctime: (i64, i64), dev: u64, ino: u64) -> Self {
        let ns = |(s, n): (i64, i64)| i128::from(s) * 1_000_000_000 + i128::from(n);
        Self {
            len,
            mtime_ns: u128::try_from(ns(mtime)).unwrap_or(0),
            ctime_ns: ns(ctime),
            dev,
            ino,
        }
    }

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

/// A directory opened once, by a walk from the root that follows no link. Files are opened and
/// looked up through it by name, so what a path names later, or a link swapped in above it, does
/// not change which directory they are read from.
#[derive(Debug)]
pub struct Dir {
    #[cfg(unix)]
    fd: File,
    #[cfg(not(unix))]
    path: PathBuf,
}

impl Dir {
    /// The directory `file` is in: its path with every link resolved once, then walked from the
    /// root a component at a time without following a link, so a link swapped in after the
    /// resolution fails the open.
    pub fn of(file: &Path) -> io::Result<Arc<Self>> {
        let parent = match file.parent() {
            Some(p) if !p.as_os_str().is_empty() => p,
            _ => Path::new("."),
        };
        let path = std::fs::canonicalize(parent)?;
        #[cfg(unix)]
        let dir = Self { fd: walk(&path)? };
        #[cfg(not(unix))]
        let dir = Self { path };
        Ok(Arc::new(dir))
    }

    /// The entry `name` of this directory, opened for reading. A link entry is followed, from
    /// this directory: a snapshot lists its files as links to blobs.
    fn open(&self, name: &OsStr) -> io::Result<File> {
        #[cfg(unix)]
        {
            use std::os::fd::AsRawFd;
            Ok(File::from(open_at(
                self.fd.as_raw_fd(),
                name,
                libc::O_RDONLY | libc::O_CLOEXEC,
            )?))
        }
        #[cfg(not(unix))]
        {
            let mut options = std::fs::OpenOptions::new();
            options.read(true);
            // Deny writers while the pin lives; a read-only open by anyone else is unaffected.
            #[cfg(windows)]
            std::os::windows::fs::OpenOptionsExt::share_mode(&mut options, 1);
            options.open(self.path.join(name))
        }
    }

    /// What the entry `name` of this directory is now.
    fn stamp(&self, name: &OsStr) -> io::Result<Stamp> {
        #[cfg(unix)]
        {
            use std::os::fd::AsRawFd;
            let name = c_name(name)?;
            // SAFETY: `st` is a plain struct that `fstatat` fills; `name` is NUL-terminated.
            let mut st: libc::stat = unsafe { std::mem::zeroed() };
            if unsafe { libc::fstatat(self.fd.as_raw_fd(), name.as_ptr(), &mut st, 0) } != 0 {
                return Err(io::Error::last_os_error());
            }
            Ok(Stamp::unix(
                st.st_size as u64,
                (st.st_mtime as i64, st.st_mtime_nsec as i64),
                (st.st_ctime as i64, st.st_ctime_nsec as i64),
                st.st_dev as u64,
                st.st_ino as u64,
            ))
        }
        #[cfg(not(unix))]
        Stamp::of(&std::fs::metadata(self.path.join(name))?)
    }

    /// Whether the entry `name` of this directory exists, as a link or as itself.
    pub fn has(&self, name: &OsStr) -> io::Result<bool> {
        #[cfg(unix)]
        {
            use std::os::fd::AsRawFd;
            let name = c_name(name)?;
            // SAFETY: `st` is a plain struct that `fstatat` fills; `name` is NUL-terminated.
            let mut st: libc::stat = unsafe { std::mem::zeroed() };
            let found = unsafe {
                libc::fstatat(self.fd.as_raw_fd(), name.as_ptr(), &mut st, libc::AT_SYMLINK_NOFOLLOW)
            };
            if found == 0 {
                return Ok(true);
            }
            match io::Error::last_os_error() {
                e if e.kind() == io::ErrorKind::NotFound => Ok(false),
                e => Err(e),
            }
        }
        #[cfg(not(unix))]
        Ok(self.path.join(name).symlink_metadata().is_ok())
    }
}

#[cfg(unix)]
fn c_name(name: &OsStr) -> io::Result<std::ffi::CString> {
    use std::os::unix::ffi::OsStrExt;
    std::ffi::CString::new(name.as_bytes())
        .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "a file name holds a NUL"))
}

/// `openat(dir, name, flags)`.
#[cfg(unix)]
fn open_at(dir: std::os::fd::RawFd, name: &OsStr, flags: libc::c_int) -> io::Result<std::os::fd::OwnedFd> {
    use std::os::fd::{FromRawFd, OwnedFd};
    let name = c_name(name)?;
    // SAFETY: `name` is NUL-terminated; a returned descriptor is owned by nothing else.
    let fd = unsafe { libc::openat(dir, name.as_ptr(), flags) };
    if fd < 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(unsafe { OwnedFd::from_raw_fd(fd) })
}

/// The directory at the absolute, link-free `path`, opened from the root one component at a
/// time with `O_NOFOLLOW`.
#[cfg(unix)]
fn walk(path: &Path) -> io::Result<File> {
    use std::os::fd::AsRawFd;
    use std::path::Component;
    let flags = libc::O_RDONLY | libc::O_DIRECTORY | libc::O_NOFOLLOW | libc::O_CLOEXEC;
    let mut dir = open_at(libc::AT_FDCWD, OsStr::new("/"), flags)?;
    for part in path.components() {
        match part {
            Component::RootDir => {}
            Component::Normal(name) => dir = open_at(dir.as_raw_fd(), name, flags)?,
            _ => return Err(io::Error::other(format!("{} is not an absolute path", path.display()))),
        }
    }
    Ok(File::from(dir))
}

/// A file opened once for measurement.
#[derive(Debug)]
pub struct Pinned {
    path: PathBuf,
    load: Load,
    dir: Arc<Dir>,
    name: OsString,
    file: File,
    stamp: Stamp,
    /// The whole file, when it is on a filesystem whose reads cannot be trusted twice.
    held: Option<Arc<Vec<u8>>>,
    /// The SHA-256 of the bytes, once they are measured.
    digest: OnceLock<[u8; 32]>,
}

static PINS: LazyLock<Mutex<HashMap<(Load, PathBuf), Weak<Pinned>>>> =
    LazyLock::new(|| Mutex::new(HashMap::new()));

impl Pinned {
    /// Open `path` in `dir`, which is the directory it is in, stamp it from the descriptor, and
    /// register it for `load`. Fails when the directory entry or the path does not name the file
    /// that was opened.
    pub fn open(load: Load, dir: &Arc<Dir>, path: &Path) -> io::Result<Arc<Self>> {
        let name = path
            .file_name()
            .ok_or_else(|| io::Error::new(io::ErrorKind::InvalidInput, format!("{} names no file", path.display())))?
            .to_os_string();
        let file = dir.open(&name)?;
        let stamp = Stamp::of(&file.metadata()?)?;
        if dir.stamp(&name)? != stamp || Stamp::of(&std::fs::metadata(path)?)? != stamp {
            return Err(changed(path, "while it was opened"));
        }
        let held = match untrusted(&file, path)? {
            Some(fs) => Some(Arc::new(hold(&file, path, stamp.len, &fs)?)),
            None => None,
        };
        let pinned = Arc::new(Self {
            path: path.to_path_buf(),
            load,
            dir: dir.clone(),
            name,
            file,
            stamp,
            held,
            digest: OnceLock::new(),
        });
        let mut pins = PINS.lock().expect("pin registry");
        pins.retain(|_, w| w.strong_count() > 0);
        pins.insert((load, path.to_path_buf()), Arc::downgrade(&pinned));
        Ok(pinned)
    }

    /// The load this file was measured for.
    pub fn load(&self) -> Load {
        self.load
    }

    /// Whether `other` pinned the same file as it was stamped, on a filesystem whose stamps hold.
    fn same_file(&self, other: &Self) -> bool {
        self.held.is_none() && other.held.is_none() && self.stamp == other.stamp
    }

    /// Whether the descriptor still shows the file as it was stamped.
    pub fn unmodified(&self) -> io::Result<()> {
        if Stamp::of(&self.file.metadata()?)? != self.stamp {
            return Err(changed(&self.path, "after it was measured"));
        }
        Ok(())
    }

    /// Whether the descriptor, the entry in the directory it was opened from, and the path all
    /// still show the file as it was stamped: a loader that read the path, not the descriptor,
    /// read these bytes only if this holds. The entry is looked up in the opened directory, so
    /// the answer does not depend on what the path resolves to above it.
    pub fn check(&self) -> io::Result<()> {
        self.unmodified()?;
        if self.dir.stamp(&self.name)? != self.stamp
            || Stamp::of(&std::fs::metadata(&self.path)?)? != self.stamp
        {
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
                "{} is not on a local filesystem and cannot be mapped; copy it to a local disk",
                self.path.display()
            )));
        }
        self.unmodified()?;
        let mut file = self.file.try_clone()?;
        file.seek(SeekFrom::Start(0))?;
        Ok(file)
    }

    /// A path that opens the measured file itself, for a library that takes a path and opens it
    /// again: it names the descriptor, so what the original path names now does not matter. The
    /// path is good while this pin lives.
    pub fn fd_path(&self) -> io::Result<PathBuf> {
        if self.held.is_some() {
            return Err(io::Error::other(format!(
                "{} is not on a local filesystem and cannot be opened again",
                self.path.display()
            )));
        }
        self.unmodified()?;
        #[cfg(unix)]
        {
            use std::os::fd::AsRawFd;
            #[cfg(target_os = "linux")]
            const FDS: &str = "/proc/self/fd";
            #[cfg(not(target_os = "linux"))]
            const FDS: &str = "/dev/fd";
            Ok(Path::new(FDS).join(self.file.as_raw_fd().to_string()))
        }
        #[cfg(not(unix))]
        Err(io::Error::other(format!(
            "{} cannot be opened again from its descriptor on this platform",
            self.path.display()
        )))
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

    /// Whether the file is not on a local filesystem, so that it was read into memory and cannot
    /// be mapped.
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
                let start = usize::try_from(self.pos).unwrap_or(usize::MAX).min(bytes.len());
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

/// Whether a filesystem of this `statfs` magic is a local one: its bytes come from a disk or from
/// memory of this host, and a second read returns the first one's bytes unless the file was
/// written. Anything not listed is not trusted: network and FUSE filesystems can answer the next
/// read from other bytes with the same attributes.
#[cfg(target_os = "linux")]
fn local(magic: u32) -> bool {
    matches!(
        magic,
        0xEF53          // ext2, ext3, ext4
        | 0x5846_5342   // xfs
        | 0x9123_683E   // btrfs
        | 0x2FC1_2FC1   // zfs
        | 0xF2F5_2010   // f2fs
        | 0xCA45_1A4E   // bcachefs
        | 0x3153_464A   // jfs
        | 0x0102_1994   // tmpfs
        | 0x8584_58F6   // ramfs
        | 0x794C_7630   // overlayfs, whose layers the container runtime mounted from local disks
        | 0x7371_7368   // squashfs
        | 0xE0F5_E1E2   // erofs
        | 0x4D44        // vfat
        | 0x2011_BAB0   // exfat
        | 0x7366_746E   // ntfs3
        | 0x9660        // iso9660
        | 0x1501_3346   // udf
    )
}

/// The name of the filesystem `file` is on when it is not a local one, else `None`.
#[cfg(target_os = "linux")]
fn untrusted(file: &File, _: &Path) -> io::Result<Option<String>> {
    use std::os::fd::AsRawFd;
    // SAFETY: `buf` is a plain struct that `fstatfs` fills for the open descriptor.
    let mut buf: libc::statfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::fstatfs(file.as_raw_fd(), &mut buf) } != 0 {
        return Err(io::Error::last_os_error());
    }
    let magic = buf.f_type as u32;
    Ok((!local(magic)).then(|| match magic {
        0x6969 => "nfs".to_string(),
        0x517B | 0xFF53_4D42 | 0xFE53_4D42 => "smb".to_string(),
        0x6573_5546 => "fuse or virtiofs".to_string(),
        0x0102_1997 => "9p".to_string(),
        other => format!("filesystem {other:#x}"),
    }))
}

#[cfg(all(unix, not(target_os = "linux")))]
fn untrusted(file: &File, _: &Path) -> io::Result<Option<String>> {
    use std::os::fd::AsRawFd;
    // SAFETY: `buf` is a plain struct that `fstatfs` fills for the open descriptor.
    let mut buf: libc::statfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::fstatfs(file.as_raw_fd(), &mut buf) } != 0 {
        return Err(io::Error::last_os_error());
    }
    const MNT_LOCAL: u64 = 0x1000;
    // SAFETY: `f_fstypename` is a NUL-terminated name the kernel filled in.
    let name = unsafe { std::ffi::CStr::from_ptr(buf.f_fstypename.as_ptr()) }.to_string_lossy().into_owned();
    let listed = matches!(name.as_str(), "apfs" | "hfs" | "ufs" | "zfs" | "msdos" | "exfat" | "tmpfs");
    Ok((!(listed && u64::from(buf.f_flags) & MNT_LOCAL != 0)).then_some(name))
}

#[cfg(windows)]
fn untrusted(_: &File, path: &Path) -> io::Result<Option<String>> {
    use std::path::{Component, Prefix};
    let resolved = std::fs::canonicalize(path)?;
    let disk = matches!(
        resolved.components().next(),
        Some(Component::Prefix(p)) if matches!(p.kind(), Prefix::Disk(_) | Prefix::VerbatimDisk(_))
    );
    Ok((!disk).then(|| "a network share".to_string()))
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

/// The pin of `path` for the load this thread has entered; with none entered, the pin the live
/// loads that pinned it share. A pin whose file has been modified since is passed over for one
/// that has not. Refused when the loads pinned different files, or a file held in memory, and
/// none is entered: the file of another load is never returned for this one's.
pub fn pin(path: &Path) -> io::Result<Option<Arc<Pinned>>> {
    let pins = PINS.lock().expect("pin registry");
    if let Some(load) = current() {
        return Ok(pins.get(&(load, path.to_path_buf())).and_then(Weak::upgrade));
    }
    let live: Vec<_> = pins
        .iter()
        .filter(|((_, p), _)| p == path)
        .filter_map(|(_, w)| w.upgrade())
        .collect();
    let fresh: Vec<_> = live.iter().filter(|p| p.unmodified().is_ok()).collect();
    let pool = if fresh.is_empty() { live.iter().collect() } else { fresh };
    let Some(first) = pool.first() else {
        return Ok(None);
    };
    if pool.iter().any(|other| !first.same_file(other)) {
        return Err(io::Error::other(format!(
            "{} is measured by loads that disagree on it and is read outside all of them",
            path.display()
        )));
    }
    Ok(Some(Arc::clone(first)))
}

/// Open `path` for a loader that maps it or reads it from the start: the file that was measured
/// when `path` is pinned, else the path.
pub fn open(path: &Path) -> io::Result<File> {
    Ok(open_pinned(path)?.0)
}

/// [`open`], with the pin the file came from when there is one.
pub fn open_pinned(path: &Path) -> io::Result<(File, Option<Arc<Pinned>>)> {
    match pin(path)? {
        Some(p) => Ok((p.file()?, Some(p))),
        None => Ok((File::open(path)?, None)),
    }
}

/// A path for a library that opens what it is given: for a pinned file one that names the measured
/// file itself (`Pinned::fd_path`), else `path`. The pin is returned with it and must outlive the
/// library's use of the path.
pub fn reopenable(path: &Path) -> io::Result<(PathBuf, Option<Arc<Pinned>>)> {
    match pin(path)? {
        Some(p) => Ok((p.fd_path()?, Some(p))),
        None => Ok((path.to_path_buf(), None)),
    }
}

/// The key weights of `path` are shared under between co-loaded models on a device: that of its
/// pin, else of the file now at the path. Refused when a pinned file has been modified.
pub fn resident(path: &Path) -> io::Result<Option<FileId>> {
    if let Some(p) = pin(path)? {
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
    match pin(path)? {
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

    /// Two directories that hold `file.bin` with other bytes, and a link at one of them.
    #[cfg(unix)]
    fn linked(name: &str) -> (PathBuf, PathBuf, PathBuf) {
        let root = scratch(name, b"unused").parent().unwrap().to_path_buf();
        let (a, b) = (root.join("a"), root.join("b"));
        std::fs::create_dir_all(&a).unwrap();
        std::fs::create_dir_all(&b).unwrap();
        std::fs::write(a.join("file.bin"), b"measured").unwrap();
        std::fs::write(b.join("file.bin"), b"swapped!").unwrap();
        let link = root.join("link");
        let _ = std::fs::remove_file(&link);
        point(&link, &a);
        (link, a, b)
    }

    #[cfg(unix)]
    fn point(link: &Path, at: &Path) {
        let _ = std::fs::remove_file(link);
        std::os::unix::fs::symlink(at, link).unwrap();
    }

    /// `path` measured by a load of its own.
    fn pinned(path: &Path) -> Arc<Pinned> {
        pinned_for(Load::new(), path)
    }

    fn pinned_for(load: Load, path: &Path) -> Arc<Pinned> {
        Pinned::open(load, &Dir::of(path).unwrap(), path).unwrap()
    }

    #[test]
    fn an_unpinned_path_opens_as_a_file() {
        let path = scratch("unpinned", b"abc");
        assert_eq!(read(&path).unwrap(), b"abc");
    }

    #[test]
    fn a_loader_never_gets_the_bytes_a_swapped_path_names() {
        let path = scratch("swap", b"measured");
        let pin = pinned(&path);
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
        let pin = pinned(&path);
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
        let pin = pinned(&path);

        std::fs::remove_file(&link).unwrap();
        std::os::unix::fs::symlink(&b, &link).unwrap();
        assert_eq!(read(&path).unwrap(), b"measured", "while the link names the other");
        assert!(pin.check().is_err(), "the path no longer names what was measured");

        std::fs::remove_file(&link).unwrap();
        std::os::unix::fs::symlink(&a, &link).unwrap();
        assert_eq!(read(&path).unwrap(), b"measured", "after the link is back");
        pin.check().unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn a_load_is_never_read_from_two_directories_when_the_path_is_swapped_mid_measurement() {
        let root = scratch("mix", b"unused").parent().unwrap().to_path_buf();
        let (a, b) = (root.join("a"), root.join("b"));
        std::fs::create_dir_all(&a).unwrap();
        std::fs::create_dir_all(&b).unwrap();
        for (d, w) in [(&a, "from a"), (&b, "from b")] {
            std::fs::write(d.join("one.bin"), w).unwrap();
            std::fs::write(d.join("two.bin"), w).unwrap();
        }
        let link = root.join("link");
        let _ = std::fs::remove_file(&link);
        std::os::unix::fs::symlink(&a, &link).unwrap();
        let load = Load::new();
        let dir = Dir::of(&link.join("one.bin")).unwrap();
        let one = Pinned::open(load, &dir, &link.join("one.bin")).unwrap();

        // The link moves between the first file and the second: the second is not opened from the
        // other directory, and the load is not a mix of the two.
        std::fs::remove_file(&link).unwrap();
        std::os::unix::fs::symlink(&b, &link).unwrap();
        let err = Pinned::open(load, &dir, &link.join("two.bin")).unwrap_err().to_string();
        assert!(err.contains("changed while it was opened"), "{err}");
        assert!(one.check().is_err(), "and the first no longer lies where the path leads");

        std::fs::remove_file(&link).unwrap();
        std::os::unix::fs::symlink(&a, &link).unwrap();
        let two = Pinned::open(load, &dir, &link.join("two.bin")).unwrap();
        let mut text = String::new();
        two.reader().unwrap().read_to_string(&mut text).unwrap();
        assert_eq!(text, "from a");
        one.check().unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn a_file_that_appears_in_the_opened_directory_is_seen_whatever_the_path_leads_to() {
        let root = scratch("absent", b"unused").parent().unwrap().to_path_buf();
        let (a, b) = (root.join("a"), root.join("b"));
        std::fs::create_dir_all(&a).unwrap();
        std::fs::create_dir_all(&b).unwrap();
        let link = root.join("link");
        let _ = std::fs::remove_file(&link);
        std::os::unix::fs::symlink(&a, &link).unwrap();
        let dir = Dir::of(&link.join("extra.json")).unwrap();
        assert!(!dir.has(OsStr::new("extra.json")).unwrap());

        std::fs::remove_file(&link).unwrap();
        std::os::unix::fs::symlink(&b, &link).unwrap();
        std::fs::write(a.join("extra.json"), b"{}").unwrap();
        assert!(!link.join("extra.json").exists(), "the path leads to a directory without it");
        assert!(dir.has(OsStr::new("extra.json")).unwrap(), "the opened directory has it");
    }

    #[cfg(unix)]
    #[test]
    fn a_second_load_of_the_same_path_never_takes_the_first_loads_pin() {
        let (link, _, b) = linked("coload");
        let path = link.join("file.bin");
        let (first, second) = (Load::new(), Load::new());
        let _one = pinned_for(first, &path);
        // The link moves, and a second load measures what the path names now.
        point(&link, &b);
        let two = pinned_for(second, &path);
        {
            let _in = first.enter();
            assert_eq!(read(&path).unwrap(), b"measured", "the first load reads what it measured");
        }
        {
            let _in = second.enter();
            assert_eq!(read(&path).unwrap(), b"swapped!", "the second reads what it measured");
        }
        assert!(
            read(&path).is_err(),
            "a read outside both loads is not answered with either one's file"
        );
        drop(two);
        assert_eq!(
            read(&path).unwrap(),
            b"measured",
            "alone again, the first load's pin answers, never the path"
        );
    }

    #[test]
    fn loads_that_pinned_one_file_are_read_outside_them_as_that_file() {
        let path = scratch("replicas", b"measured");
        let (_one, _two) = (pinned(&path), pinned(&path));
        assert_eq!(read(&path).unwrap(), b"measured");
    }

    #[test]
    fn a_pin_whose_file_was_rewritten_gives_way_to_the_load_that_measured_the_rewrite() {
        let path = scratch("rewritten", b"measured");
        let _old = pinned(&path);
        settle();
        std::fs::write(&path, b"rewritten").unwrap();
        let _new = pinned(&path);
        assert_eq!(read(&path).unwrap(), b"rewritten");
    }

    #[test]
    fn a_load_that_pinned_a_path_is_found_by_a_reader_outside_any_load_while_it_is_alone() {
        let path = scratch("alone", b"measured");
        let _pin = pinned(&path);
        assert_eq!(read(&path).unwrap(), b"measured");
    }

    #[test]
    fn a_reader_inside_a_load_does_not_find_another_loads_pin() {
        let path = scratch("other", b"measured");
        let _pin = pinned(&path);
        let _in = Load::new().enter();
        let aside = path.with_extension("aside");
        std::fs::rename(&path, &aside).unwrap();
        std::fs::write(&path, b"other").unwrap();
        assert_eq!(read(&path).unwrap(), b"other", "this load pinned nothing at the path");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn a_library_that_opens_a_path_again_is_given_the_measured_file_not_the_path() {
        let (link, a, b) = linked("reopen");
        let path = link.join("file.bin");
        let load = Load::new();
        let _pin = pinned_for(load, &path);
        let _in = load.enter();
        point(&link, &b);
        assert_eq!(std::fs::read(&path).unwrap(), b"swapped!", "the path leads to the other file");
        let (again, held) = reopenable(&path).unwrap();
        assert!(held.is_some());
        assert_ne!(again, path, "the library is not given the path");
        assert_eq!(std::fs::read(&again).unwrap(), b"measured");
        assert_eq!(std::fs::read(&again).unwrap(), b"measured", "and every time it asks");
        assert!(reopenable(&a.join("file.bin")).unwrap().1.is_none(), "a path no load pinned is itself");
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn only_a_listed_local_filesystem_is_trusted() {
        for magic in [0xEF53, 0x5846_5342, 0x9123_683E, 0x0102_1994, 0x794C_7630] {
            assert!(local(magic), "{magic:#x}");
        }
        for (magic, what) in [
            (0x6969, "nfs"),
            (0xFF53_4D42, "cifs"),
            (0x6573_5546, "fuse"),
            (0x0102_1997, "9p"),
            (0x6573_5547, "an unknown one"),
            (0, "none"),
        ] {
            assert!(!local(magic), "{what} is not trusted");
        }
    }

    #[test]
    fn weights_are_shared_under_the_bytes_that_were_measured() {
        let path = scratch("resident", b"original");
        let first = pinned(&path);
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

        let second = pinned(&path);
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
        let dir = Dir::of(&path).unwrap();
        let pin = Pinned {
            path: path.clone(),
            load: Load::new(),
            dir,
            name: OsString::from("file.bin"),
            file: File::open(&path).unwrap(),
            stamp: Stamp::of(&std::fs::metadata(&path).unwrap()).unwrap(),
            held: Some(Arc::new(b"on a share".to_vec())),
            digest: OnceLock::new(),
        };
        assert!(pin.is_held());
        assert!(pin.file().is_err(), "a mapping would fault in bytes the share can change");
        assert!(pin.fd_path().is_err(), "a library cannot open it again");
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
        assert!(!pinned(&path).is_held());
    }

    #[test]
    fn a_pin_that_is_dropped_stops_serving() {
        let path = scratch("drop", b"one");
        drop(pinned(&path));
        std::fs::write(&path, b"two").unwrap();
        assert_eq!(read(&path).unwrap(), b"two");
    }
}
