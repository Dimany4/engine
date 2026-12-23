//! AMD XDNA executor: XLM-RoBERTa embeddings with the weight multiplications
//! on the NPU and everything else on the CPU.
//!
//! The NPU kernels are mlir-aie's whole-array matrix multiply, compiled ahead
//! of time by `scripts/xdna/build_kernels.py` for XDNA1 or XDNA2. Inputs and
//! weights are rounded to bf16; products accumulate in f32. XRT is reached
//! through `scripts/xdna/xrt_shim.cpp`, loaded at run time.

use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use anyhow::{anyhow, Context, Result};
use libloading::{Library, Symbol};
use rayon::prelude::*;
use serde::Deserialize;

use crate::npu::executor::{BucketSpec, GraphBundle, GraphExecutor, ProbeStatus};
use crate::npu::hybrid_encoder::{
    multiply, CpuProjector, EncoderConfig, HybridEncoder, Projection, Projector,
};

/// Environment variable naming the XRT shim library.
pub const XDNA_LIB_ENV: &str = "HANZO_NPU_XDNA_LIB";
/// Numerics of the CPU reference, the same encoder in f32 without the NPU.
const REFERENCE_NUMERICS: &str = "cpu-f32";
/// Overrides the NPU generation read from the device name: `npu` or `npu2`.
pub const XDNA_TARGET_ENV: &str = "HANZO_NPU_XDNA_TARGET";

const DEFAULT_LIB: &str = "libhanzo_xdna.so";
const SHIM_ABI: u32 = 1;
const COMMAND_TIMEOUT_MS: u32 = 5_000;
const MESSAGE_BYTES: usize = 512;

// Kernel argument positions, which select each buffer's memory bank.
const ARG_INSTRUCTIONS: c_int = 1;
const ARG_A: c_int = 3;
const ARG_B: c_int = 4;
const ARG_C: c_int = 5;

type DeviceFn = unsafe extern "C" fn(*mut c_char, usize, *mut c_char, usize) -> c_int;
type OpenFn = unsafe extern "C" fn(*const c_char, *mut *mut c_void, *mut c_char, usize) -> c_int;
type CloseFn = unsafe extern "C" fn(*mut c_void);
type AllocFn = unsafe extern "C" fn(
    *mut c_void,
    c_int,
    usize,
    *mut u32,
    *mut *mut c_void,
    *mut c_char,
    usize,
) -> c_int;
type SyncFn = unsafe extern "C" fn(*mut c_void, u32, c_int, usize, *mut c_char, usize) -> c_int;
type RunFn =
    unsafe extern "C" fn(*mut c_void, u32, u32, u32, u32, u32, u32, *mut c_char, usize) -> c_int;

/// Call a shim function that reports failure through a message buffer.
fn checked(what: &str, call: impl FnOnce(*mut c_char, usize) -> c_int) -> Result<()> {
    let mut message = [0u8; MESSAGE_BYTES];
    if call(message.as_mut_ptr().cast(), message.len()) == 0 {
        return Ok(());
    }
    let text = CStr::from_bytes_until_nul(&message)
        .map(|m| m.to_string_lossy().into_owned())
        .unwrap_or_default();
    Err(anyhow!("{what}: {text}"))
}

struct Shim {
    device: DeviceFn,
    open: OpenFn,
    close: CloseFn,
    alloc: AllocFn,
    sync: SyncFn,
    run: RunFn,
    // The functions above point into it.
    _library: Library,
}

impl Shim {
    fn load() -> Result<Self> {
        let path = std::env::var(XDNA_LIB_ENV)
            .ok()
            .filter(|p| !p.trim().is_empty())
            .unwrap_or_else(|| DEFAULT_LIB.to_string());
        // SAFETY: loading runs only the initializers of XRT and the shim.
        let library = unsafe { Library::new(&path) }
            .map_err(|e| anyhow!("loading `{path}` (set {XDNA_LIB_ENV}): {e}"))?;
        // SAFETY: the signatures match scripts/xdna/xrt_shim.cpp, whose ABI
        // number is checked before any other function is used.
        unsafe {
            let abi: Symbol<unsafe extern "C" fn() -> u32> = library.get(b"hanzo_xdna_abi\0")?;
            let found = abi();
            if found != SHIM_ABI {
                anyhow::bail!("`{path}` has ABI {found}, expected {SHIM_ABI}");
            }
            Ok(Self {
                device: *library.get::<DeviceFn>(b"hanzo_xdna_device\0")?,
                open: *library.get::<OpenFn>(b"hanzo_xdna_open\0")?,
                close: *library.get::<CloseFn>(b"hanzo_xdna_close\0")?,
                alloc: *library.get::<AllocFn>(b"hanzo_xdna_alloc\0")?,
                sync: *library.get::<SyncFn>(b"hanzo_xdna_sync\0")?,
                run: *library.get::<RunFn>(b"hanzo_xdna_run\0")?,
                _library: library,
            })
        }
    }

    fn device_name(&self) -> Result<String> {
        let mut name = [0u8; MESSAGE_BYTES];
        checked("opening the NPU", |err, len| {
            // SAFETY: both buffers are writable for the lengths passed.
            unsafe { (self.device)(name.as_mut_ptr().cast(), name.len(), err, len) }
        })?;
        Ok(CStr::from_bytes_until_nul(&name)?
            .to_string_lossy()
            .into_owned())
    }
}

/// The kernel target of an XRT device name.
fn target_of(device: &str) -> Option<&'static str> {
    let name = device.to_ascii_lowercase();
    // XRT's own names end in a generation number; older ones use the codename.
    let number = name.rsplit_once("npu").map_or("", |(_, tail)| tail.trim());
    let named = |keys: &[&str]| keys.iter().any(|k| name.contains(k));
    if number == "1" || named(&["phoenix", "hawk"]) {
        Some("npu")
    } else if matches!(number, "4" | "5" | "6") || named(&["strix", "krackan"]) {
        Some("npu2")
    } else {
        None
    }
}

#[derive(Debug, Clone, Deserialize)]
struct Stream {
    rows: usize,
    inner: usize,
    cols: usize,
    file: String,
}

/// `kernels.json`, written by `scripts/xdna/build_kernels.py`.
#[derive(Debug, Clone, Deserialize)]
struct KernelIndex {
    target: String,
    arithmetic: String,
    xclbin: String,
    streams: Vec<Stream>,
}

/// A file named by `kernels.json`, which must sit beside it.
fn sibling(dir: &Path, name: &str) -> Result<PathBuf> {
    if Path::new(name).file_name() != Some(name.as_ref()) {
        anyhow::bail!("kernel file `{name}` is not a plain file name");
    }
    Ok(dir.join(name))
}

impl KernelIndex {
    fn read(path: &Path) -> Result<Self> {
        let raw =
            std::fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
        let index: Self = serde_json::from_str(&raw)
            .with_context(|| format!("{} is not a kernel index", path.display()))?;
        if index
            .streams
            .iter()
            .any(|s| s.rows == 0 || s.inner == 0 || s.cols == 0)
        {
            anyhow::bail!("{} lists an empty shape", path.display());
        }
        Ok(index)
    }

    fn check_target(&self, device: &str) -> Result<()> {
        let target = match std::env::var(XDNA_TARGET_ENV) {
            Ok(t) if !t.trim().is_empty() => t,
            _ => target_of(device)
                .ok_or_else(|| {
                    anyhow!("unknown NPU `{device}`; set {XDNA_TARGET_ENV} to npu or npu2")
                })?
                .to_string(),
        };
        if target != self.target {
            anyhow::bail!(
                "the kernels are for `{}`, but `{device}` needs `{target}`",
                self.target
            );
        }
        Ok(())
    }
}

/// One device buffer and its host mapping.
struct Buffer {
    index: u32,
    host: *mut c_void,
    bytes: usize,
}

/// A hardware context with one xclbin loaded.
struct Session {
    handle: *mut c_void,
    shim: Shim,
    /// Set once any NPU command fails or times out so no subsequent sync/run
    /// can ever trust stale DMA buffers even against an older shim binary.
    poisoned: bool,
}

// SAFETY: XRT objects may move between threads; `Session` is used by one
// thread at a time because its methods that touch the device take `&mut self`
// or run under the executor's lock.
unsafe impl Send for Session {}

impl Session {
    fn open(shim: Shim, xclbin: &Path) -> Result<Self> {
        let path = CString::new(
            xclbin
                .to_str()
                .ok_or_else(|| anyhow!("kernel path is not UTF-8"))?,
        )?;
        let mut handle = std::ptr::null_mut();
        checked("loading the NPU kernels", |err, len| {
            // SAFETY: `path` is NUL-terminated and the outputs are writable.
            unsafe { (shim.open)(path.as_ptr(), &mut handle, err, len) }
        })?;
        Ok(Self { handle, shim, poisoned: false })
    }

    fn alloc(&mut self, arg: c_int, bytes: usize) -> Result<Buffer> {
        let (mut index, mut host) = (0, std::ptr::null_mut());
        checked("allocating NPU memory", |err, len| {
            // SAFETY: the handle is open and the outputs are writable.
            unsafe { (self.shim.alloc)(self.handle, arg, bytes, &mut index, &mut host, err, len) }
        })
        .context("the locked-memory limit (`ulimit -l`) may be too low")?;
        if host.is_null() {
            anyhow::bail!("an NPU buffer has no host mapping");
        }
        Ok(Buffer { index, host, bytes })
    }

    fn sync(&mut self, buffer: &Buffer, from_device: bool, bytes: usize) -> Result<()> {
        if self.poisoned {
            anyhow::bail!("XDNA NPU session poisoned after prior timeout/failure; reopen before continuing");
        }
        checked("synchronizing NPU memory", |err, len| {
            // SAFETY: the handle is open; XRT checks the index and size.
            unsafe {
                (self.shim.sync)(
                    self.handle,
                    buffer.index,
                    c_int::from(from_device),
                    bytes,
                    err,
                    len,
                )
            }
        })
    }

    fn run(&mut self, code: &Buffer, a: &Buffer, b: &Buffer, c: &Buffer) -> Result<()> {
        if self.poisoned {
            anyhow::bail!("XDNA NPU session poisoned after prior timeout/failure; reopen before continuing");
        }
        let words = u32::try_from(code.bytes / 4)?;
        let res = checked("running an NPU multiplication", |err, len| {
            // SAFETY: the handle is open and the buffers belong to it.
            unsafe {
                (self.shim.run)(
                    self.handle,
                    code.index,
                    words,
                    a.index,
                    b.index,
                    c.index,
                    COMMAND_TIMEOUT_MS,
                    err,
                    len,
                )
            }
        });
        if res.is_err() {
            self.poisoned = true;
        }
        res
    }
}

impl Drop for Session {
    fn drop(&mut self) {
        // SAFETY: the handle came from `open` and is closed once.
        unsafe { (self.shim.close)(self.handle) }
    }
}

/// Round to the nearest bf16, ties to even.
fn to_bf16(x: f32) -> u16 {
    let bits = x.to_bits();
    (bits.wrapping_add(0x7fff + ((bits >> 16) & 1)) >> 16) as u16
}

const PARALLEL_VALUES: usize = 1 << 15;

fn fill_bf16(out: &mut [u16], x: &[f32]) {
    out.par_chunks_mut(PARALLEL_VALUES)
        .zip(x.par_chunks(PARALLEL_VALUES))
        .for_each(|(out, x)| {
            for (o, &x) in out.iter_mut().zip(x) {
                *o = to_bf16(x);
            }
        });
}

struct Compiled {
    rows: usize,
    inner: usize,
    cols: usize,
    code: Buffer,
}

struct NpuProjector {
    session: Session,
    /// By ascending rows.
    compiled: Vec<Compiled>,
    weights: Vec<Buffer>,
    a: Buffer,
    c: Buffer,
    config: EncoderConfig,
    npu_us: Arc<Mutex<u128>>,
}

// SAFETY: the raw host mappings belong to `session` and move with it.
unsafe impl Send for NpuProjector {}

impl NpuProjector {
    fn new(
        dir: &Path,
        index: &KernelIndex,
        config: EncoderConfig,
        npu_us: Arc<Mutex<u128>>,
    ) -> Result<Self> {
        let shim = Shim::load()?;
        index.check_target(&shim.device_name()?)?;
        let mut session = Session::open(shim, &sibling(dir, &index.xclbin)?)?;
        let mut compiled = Vec::new();
        let (mut a_values, mut c_values) = (0, 0);
        for stream in &index.streams {
            let bytes = std::fs::read(sibling(dir, &stream.file)?)
                .with_context(|| format!("reading instruction stream {}", stream.file))?;
            if bytes.is_empty() || bytes.len() % 4 != 0 {
                anyhow::bail!("instruction stream {} is malformed", stream.file);
            }
            let code = session.alloc(ARG_INSTRUCTIONS, bytes.len())?;
            // SAFETY: the mapping holds `bytes.len()` bytes.
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), code.host.cast(), bytes.len());
            }
            session.sync(&code, false, bytes.len())?;
            a_values = a_values.max(stream.rows * stream.inner);
            c_values = c_values.max(stream.rows * stream.cols);
            compiled.push(Compiled {
                rows: stream.rows,
                inner: stream.inner,
                cols: stream.cols,
                code,
            });
        }
        compiled.sort_by_key(|s| s.rows);
        for which in Projection::ALL {
            let (inner, cols) = which.dims(&config);
            if !compiled.iter().any(|s| s.inner == inner && s.cols == cols) {
                anyhow::bail!("no NPU kernel multiplies {inner} by {cols}");
            }
        }
        let a = session.alloc(ARG_A, a_values * 2)?;
        let c = session.alloc(ARG_C, c_values * 4)?;
        Ok(Self {
            session,
            compiled,
            weights: Vec::new(),
            a,
            c,
            config,
            npu_us,
        })
    }

    /// The largest shape that `rows` fill, else the smallest one.
    fn pick(&self, rows: usize, inner: usize, cols: usize) -> Result<usize> {
        let mut fits = (0..self.compiled.len())
            .filter(|&i| self.compiled[i].inner == inner && self.compiled[i].cols == cols);
        let smallest = fits
            .next()
            .ok_or_else(|| anyhow!("no NPU kernel multiplies {inner} by {cols}"))?;
        Ok(fits
            .take_while(|&i| self.compiled[i].rows <= rows)
            .last()
            .unwrap_or(smallest))
    }

    /// Run compiled shape `shape` on `x`, at most its rows, by weight `weight`.
    fn run(&mut self, shape: usize, weight: usize, x: &[f32], out: &mut [f32]) -> Result<()> {
        let Compiled {
            rows, inner, cols, ..
        } = self.compiled[shape];
        let b = self
            .weights
            .get(weight)
            .ok_or_else(|| anyhow!("no NPU weight {weight}"))?;
        if x.len() > rows * inner || b.bytes != inner * cols * 2 || out.len() > rows * cols {
            anyhow::bail!("an NPU multiplication does not fit {rows}x{inner}x{cols}");
        }
        // SAFETY: `a` holds the largest `rows * inner` bf16 values, and the
        // device is idle.
        let a = unsafe { std::slice::from_raw_parts_mut(self.a.host.cast::<u16>(), rows * inner) };
        let (used, padding) = a.split_at_mut(x.len());
        fill_bf16(used, x);
        padding.fill(0);
        self.session.sync(&self.a, false, rows * inner * 2)?;
        let start = Instant::now();
        self.session
            .run(&self.compiled[shape].code, &self.a, b, &self.c)?;
        if let Ok(mut us) = self.npu_us.lock() {
            *us += start.elapsed().as_micros();
        }
        self.session.sync(&self.c, true, out.len() * 4)?;
        // SAFETY: `c` holds the largest `rows * cols` f32 values, and the
        // device is done writing them.
        let c = unsafe { std::slice::from_raw_parts(self.c.host.cast::<f32>(), out.len()) };
        out.par_chunks_mut(PARALLEL_VALUES)
            .zip(c.par_chunks(PARALLEL_VALUES))
            .for_each(|(out, c)| out.copy_from_slice(c));
        Ok(())
    }
}

impl Projector for NpuProjector {
    fn add_weight(&mut self, _which: Projection, weight: Vec<f32>) -> Result<()> {
        let bytes = weight.len() * 2;
        let buffer = self.session.alloc(ARG_B, bytes)?;
        // SAFETY: the mapping holds `weight.len()` bf16 values.
        let host =
            unsafe { std::slice::from_raw_parts_mut(buffer.host.cast::<u16>(), weight.len()) };
        fill_bf16(host, &weight);
        self.session.sync(&buffer, false, bytes)?;
        self.weights.push(buffer);
        Ok(())
    }

    fn project(
        &mut self,
        layer: usize,
        which: Projection,
        x: &[f32],
        out: &mut [f32],
    ) -> Result<()> {
        let (inner, cols) = which.dims(&self.config);
        let weight = layer * Projection::ALL.len() + which as usize;
        let (mut x, mut out) = (x, out);
        while !x.is_empty() {
            let shape = self.pick(x.len() / inner, inner, cols)?;
            let rows = self.compiled[shape].rows.min(x.len() / inner);
            let (now, rest) = x.split_at(rows * inner);
            let (now_out, rest_out) = std::mem::take(&mut out).split_at_mut(rows * cols);
            self.run(shape, weight, now, now_out)?;
            (x, out) = (rest, rest_out);
        }
        Ok(())
    }
}

/// Executor for XLM-RoBERTa embeddings on an AMD XDNA NPU.
///
/// The model directory holds the checkpoint (`config.json` and
/// `model.safetensors` or `pytorch_model.bin`). Each bucket names the same
/// `kernels.json`; its batch and sequence length only bound a request.
pub struct XdnaExecutor {
    offload: bool,
    model_dir: PathBuf,
    shapes: Vec<BucketSpec>,
    encoder: Mutex<Option<HybridEncoder>>,
    npu_us: Arc<Mutex<u128>>,
}

impl XdnaExecutor {
    pub fn new() -> Self {
        Self::with_offload(true)
    }

    /// The same encoder in f32 on the CPU, to compare with.
    pub fn reference() -> Self {
        Self::with_offload(false)
    }

    fn with_offload(offload: bool) -> Self {
        Self {
            offload,
            model_dir: PathBuf::new(),
            shapes: Vec::new(),
            encoder: Mutex::new(None),
            npu_us: Arc::default(),
        }
    }
}

impl Default for XdnaExecutor {
    fn default() -> Self {
        Self::new()
    }
}

/// The token ids of each row that has any, checking that padding is only at the end.
fn sequences(ids: &[u32], mask: &[u8], seq: usize) -> Result<Vec<Vec<u32>>> {
    ids.chunks(seq)
        .zip(mask.chunks(seq))
        .map(|(ids, mask)| {
            let len = mask.iter().take_while(|&&m| m != 0).count();
            if mask[len..].iter().any(|&m| m != 0) {
                anyhow::bail!("the attention mask has padding before a token");
            }
            Ok(ids[..len].to_vec())
        })
        .collect()
}

impl GraphExecutor for XdnaExecutor {
    fn name(&self) -> &'static str {
        if self.offload {
            "xdna"
        } else {
            "xdna-cpu-reference"
        }
    }

    fn tier(&self) -> &'static str {
        "hybrid"
    }

    fn probe(&self) -> ProbeStatus {
        if !self.offload {
            return ProbeStatus::Available;
        }
        match Shim::load().and_then(|shim| shim.device_name()) {
            Ok(_) => ProbeStatus::Available,
            Err(e) => ProbeStatus::Unavailable(format!("{e:#}")),
        }
    }

    fn is_reentrant(&self) -> bool {
        false
    }

    fn set_model_dir(&mut self, dir: &Path) {
        self.model_dir = dir.to_path_buf();
    }

    fn load(&mut self, bundle: &GraphBundle) -> Result<()> {
        let config = EncoderConfig::read(&self.model_dir.join("config.json"))?;
        let first = bundle
            .graphs
            .first()
            .ok_or_else(|| anyhow!("the manifest lists no graph"))?;
        if bundle.graphs.iter().any(|g| g.file_name != first.file_name) {
            anyhow::bail!("every bucket must name the same kernels.json");
        }
        if first.hidden_dim != config.hidden_size {
            anyhow::bail!(
                "the manifest says hidden_dim {}, the model {}",
                first.hidden_dim,
                config.hidden_size
            );
        }
        // Vectors of different arithmetic must not carry the same fingerprint.
        let check_numerics = |actual: &str| -> Result<()> {
            if bundle.numerics != actual {
                anyhow::bail!(
                    "the manifest's numerics are `{}`, but this model gives `{actual}`",
                    bundle.numerics
                );
            }
            Ok(())
        };
        let projector: Box<dyn Projector> = if self.offload {
            let path = self.model_dir.join(&first.file_name);
            let index = KernelIndex::read(&path)?;
            check_numerics(&format!("xdna-{}", index.arithmetic))?;
            Box::new(NpuProjector::new(
                path.parent().unwrap_or(&self.model_dir),
                &index,
                config.clone(),
                self.npu_us.clone(),
            )?)
        } else {
            check_numerics(REFERENCE_NUMERICS)?;
            Box::new(CpuProjector::new(config.clone()))
        };
        let encoder = HybridEncoder::load(&self.model_dir, config, projector)?;
        *self
            .encoder
            .lock()
            .map_err(|_| anyhow!("XDNA state lock poisoned"))? = Some(encoder);
        self.shapes = bundle.graphs.clone();
        Ok(())
    }

    fn shapes(&self) -> &[BucketSpec] {
        &self.shapes
    }

    /// Returns each row's first hidden state, `[batch, hidden]`: the manifest
    /// must say `pooling = "graph"`.
    fn run(
        &self,
        input_ids: &[u32],
        attention_mask: &[u8],
        bucket: &BucketSpec,
    ) -> Result<Vec<f32>> {
        let cells = bucket
            .batch
            .checked_mul(bucket.seq)
            .filter(|&n| n > 0)
            .ok_or_else(|| anyhow!("bad bucket shape"))?;
        if input_ids.len() != cells || attention_mask.len() != cells {
            anyhow::bail!(
                "input length {} and mask length {} must both equal {cells}",
                input_ids.len(),
                attention_mask.len()
            );
        }
        let mut rows = sequences(input_ids, attention_mask, bucket.seq)?;
        // Unused rows of the bucket are all padding, after the real ones.
        let used = rows
            .iter()
            .rposition(|r| !r.is_empty())
            .map_or(0, |i| i + 1);
        rows.truncate(used);
        let start = Instant::now();
        let mut guard = self
            .encoder
            .lock()
            .map_err(|_| anyhow!("XDNA state lock poisoned"))?;
        let encoder = guard
            .as_mut()
            .ok_or_else(|| anyhow!("no XDNA model is loaded"))?;
        let mut out = encoder.first_states(&rows)?;
        out.resize(bucket.batch * bucket.hidden_dim, 0.);
        if let Ok(mut us) = self.npu_us.lock() {
            tracing::debug!(
                rows = used,
                total_us = start.elapsed().as_micros() as u64,
                npu_us = *us as u64,
                "xdna encode"
            );
            *us = 0;
        }
        Ok(out)
    }

    fn close(&mut self) -> Result<()> {
        *self
            .encoder
            .lock()
            .map_err(|_| anyhow!("XDNA state lock poisoned"))? = None;
        self.shapes.clear();
        Ok(())
    }
}

/// One compiled shape compared with the CPU.
#[derive(Debug, Clone, serde::Serialize)]
pub struct XdnaShapeCheck {
    pub rows: usize,
    pub inner: usize,
    pub cols: usize,
    /// Largest element error over the largest expected magnitude, worst round.
    pub max_error: f64,
    pub npu_ms: f64,
    /// Including rounding, copies and cache maintenance.
    pub total_ms: f64,
    /// f32 on every core.
    pub cpu_ms: f64,
}

/// The NPU's name and the kernel target it needs, `None` when unrecognized.
pub fn xdna_device() -> Result<(String, Option<&'static str>)> {
    let name = Shim::load()?.device_name()?;
    let target = target_of(&name);
    Ok((name, target))
}

/// Multiply random matrices of every compiled shape on the NPU and the CPU,
/// `rounds` times with fresh inputs. Times are medians.
///
/// The CPU reference multiplies the same bf16-rounded operands in f32, so the
/// error is the NPU's own.
pub fn xdna_check_kernels(kernels: &Path, rounds: usize) -> Result<Vec<XdnaShapeCheck>> {
    use rand::{rngs::StdRng, Rng, SeedableRng};

    let index = KernelIndex::read(kernels)?;
    let (hidden, ffn) = index
        .streams
        .iter()
        .filter(|s| s.inner < s.cols)
        .map(|s| (s.inner, s.cols))
        .max_by_key(|&(_, cols)| cols)
        .ok_or_else(|| anyhow!("{} has no widening shape", kernels.display()))?;
    let config = EncoderConfig {
        model_type: "xlm-roberta".to_string(),
        hidden_act: "gelu".to_string(),
        vocab_size: 1,
        hidden_size: hidden,
        num_hidden_layers: 1,
        num_attention_heads: 1,
        intermediate_size: ffn,
        max_position_embeddings: 1,
        layer_norm_eps: 1e-5,
        pad_token_id: 0,
    };
    let npu_us = Arc::new(Mutex::new(0));
    let dir = kernels.parent().unwrap_or(Path::new("."));
    let mut npu = NpuProjector::new(dir, &index, config.clone(), npu_us.clone())?;
    let mut rng = StdRng::seed_from_u64(7);
    let mut random = |n: usize| -> Vec<f32> {
        (0..n)
            .map(|_| {
                let x: f32 = rng.random_range(-1.0..1.0);
                f32::from_bits(u32::from(to_bf16(x)) << 16)
            })
            .collect()
    };
    let mut weights = Vec::new();
    for which in Projection::ALL {
        let (inner, cols) = which.dims(&config);
        let weight = random(inner * cols);
        npu.add_weight(which, weight.clone())?;
        weights.push(weight);
    }
    let median = |mut xs: Vec<f64>| {
        xs.sort_by(f64::total_cmp);
        xs.get(xs.len() / 2).copied().unwrap_or(f64::NAN)
    };
    let mut checks = Vec::new();
    for shape in 0..npu.compiled.len() {
        let Compiled {
            rows, inner, cols, ..
        } = npu.compiled[shape];
        let Some(which) = Projection::ALL
            .into_iter()
            .find(|w| w.dims(&config) == (inner, cols))
        else {
            continue;
        };
        let mut max_error = 0f64;
        let (mut npu_ms, mut total_ms, mut cpu_ms) = (Vec::new(), Vec::new(), Vec::new());
        for _ in 0..rounds {
            let x = random(rows * inner);
            let mut want = vec![0f32; rows * cols];
            let start = Instant::now();
            multiply(
                &x,
                &weights[which as usize],
                &mut want,
                inner,
                cols,
                gemm::Parallelism::Rayon(0),
            );
            cpu_ms.push(start.elapsed().as_secs_f64() * 1e3);
            let mut got = vec![f32::NAN; rows * cols];
            *npu_us.lock().map_err(|_| anyhow!("timer lock poisoned"))? = 0;
            let start = Instant::now();
            npu.run(shape, which as usize, &x, &mut got)?;
            total_ms.push(start.elapsed().as_secs_f64() * 1e3);
            npu_ms.push(*npu_us.lock().map_err(|_| anyhow!("timer lock poisoned"))? as f64 / 1e3);
            let peak = want.iter().fold(0f32, |m, v| m.max(v.abs()));
            for (w, g) in want.iter().zip(&got) {
                let error = f64::from((w - g).abs()) / f64::from(peak);
                // A NaN counts as an unbounded error.
                max_error = max_error.max(if error.is_nan() { f64::INFINITY } else { error });
            }
        }
        checks.push(XdnaShapeCheck {
            rows,
            inner,
            cols,
            max_error,
            npu_ms: median(npu_ms),
            total_ms: median(total_ms),
            cpu_ms: median(cpu_ms),
        });
    }
    Ok(checks)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bf16_rounds_to_nearest_even() {
        let one = 0x3f80_0000u32;
        let bf = |bits: u32| to_bf16(f32::from_bits(bits));
        assert_eq!(bf(one), 0x3f80);
        assert_eq!(bf(one + 0x7fff), 0x3f80);
        assert_eq!(bf(one + 0x8000), 0x3f80);
        assert_eq!(bf(one + 0x8001), 0x3f81);
        assert_eq!(bf(one + 0x1_8000), 0x3f82);
        assert_eq!(to_bf16(-0.0), 0x8000);
    }

    #[test]
    fn maps_device_names_to_kernel_targets() {
        assert_eq!(target_of("RyzenAI-npu1"), Some("npu"));
        assert_eq!(target_of("NPU Phoenix"), Some("npu"));
        assert_eq!(target_of("RyzenAI-npu5"), Some("npu2"));
        assert_eq!(target_of("NPU Strix Halo"), Some("npu2"));
        assert_eq!(target_of("RyzenAI-npu10"), None);
        assert_eq!(target_of("something else"), None);
    }

    #[test]
    fn splits_rows_and_rejects_leading_padding() {
        let rows = sequences(&[5, 6, 0, 7, 0, 0], &[1, 1, 0, 1, 0, 0], 3).unwrap();
        assert_eq!(rows, vec![vec![5, 6], vec![7]]);
        assert!(sequences(&[0, 5], &[0, 1], 2).is_err());
    }

    #[test]
    fn kernel_files_must_sit_beside_the_index() {
        let dir = Path::new("/kernels");
        assert!(sibling(dir, "mm.xclbin").is_ok());
        assert!(sibling(dir, "../mm.xclbin").is_err());
        assert!(sibling(dir, "/mm.xclbin").is_err());
        assert!(sibling(dir, "..").is_err());
    }

    #[test]
    fn rejects_wrong_input_length_before_loading() {
        let bucket = BucketSpec {
            batch: 1,
            seq: 8,
            dtype: "bf16".to_string(),
            hidden_dim: 4,
            file_name: "k/kernels.json".to_string(),
        };
        let err = XdnaExecutor::new().run(&[1], &[1], &bucket).unwrap_err();
        assert!(err.to_string().contains("must both equal 8"));
    }
}

#[cfg(test)]
mod xdna_poison_tests {
    use super::*;

    #[test]
    fn xdna_target_detection_distinguishes_xdna1_and_xdna2() {
        assert_eq!(target_of("RyzenAI-npu1"), Some("npu"));
        assert_eq!(target_of("RyzenAI-npu4"), Some("npu2"));
        assert_eq!(target_of("RyzenAI-npu5"), Some("npu2"));
        assert_eq!(target_of("RyzenAI-npu6"), Some("npu2"));
    }
}
