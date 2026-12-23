use float8::F8E4M3;
use hanzo_ml::{DType, Device, Error, IndexOp, Result, Shape, Storage, Tensor, WithDType};
use hanzo_nn::var_builder::{Backend, SimpleBackend, VarBuilderArgs};
use regex::Regex;
use safetensors::tensor as st;
use safetensors::tensor::SafeTensors;
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

const UQFF_DUMMY_TENSOR_MARKER: &str = "__hanzo_uqff_dummy_tensor__";

fn marked_uqff_dummy_tensor(name: &str) -> Option<&str> {
    name.strip_prefix(UQFF_DUMMY_TENSOR_MARKER)
        .and_then(|path| path.strip_prefix('.'))
}

fn matches_dummy_regex(make_dummy_regexes: &Option<Arc<Vec<Regex>>>, path: &str) -> bool {
    make_dummy_regexes
        .as_ref()
        .is_some_and(|regexes| regexes.iter().any(|regex| regex.is_match(path)))
}

fn convert_slice<T: WithDType>(data: &[u8], shape: &[usize], device: &Device) -> Result<Tensor> {
    let size_in_bytes = T::DTYPE.size_in_bytes();
    let elem_count = data.len() / size_in_bytes;
    if (data.as_ptr() as usize).is_multiple_of(size_in_bytes) {
        // SAFETY This is safe because we just checked that this
        // was correctly aligned.
        let data: &[T] =
            unsafe { std::slice::from_raw_parts(data.as_ptr() as *const T, elem_count) };
        Tensor::from_slice(data, shape, device)
    } else {
        // XXX: We need to specify `T` here, otherwise the compiler will infer u8 because of the following cast
        // Making this vector too small to fit a full f16/f32/f64 weights, resulting in out-of-bounds access
        let mut c: Vec<T> = Vec::with_capacity(elem_count);
        // SAFETY: We just created c, so the allocated memory is necessarily
        // contiguous and non overlapping with the view's data.
        // We're downgrading the `c` pointer from T to u8, which removes alignment
        // constraints.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), c.as_mut_ptr() as *mut u8, data.len());
            c.set_len(elem_count)
        }
        Tensor::from_slice(&c, shape, device)
    }
}

fn convert_slice_with_cast<T: Sized + Copy, U: WithDType, F: Fn(T) -> Result<U>>(
    data: &[u8],
    shape: &[usize],
    device: &Device,
    conv: F,
) -> Result<Tensor> {
    let size_in_bytes = std::mem::size_of::<T>();
    let elem_count = data.len() / size_in_bytes;
    if (data.as_ptr() as usize).is_multiple_of(size_in_bytes) {
        // SAFETY This is safe because we just checked that this
        // was correctly aligned.
        let data: &[T] =
            unsafe { std::slice::from_raw_parts(data.as_ptr() as *const T, elem_count) };
        let data = data.iter().map(|t| conv(*t)).collect::<Result<Vec<_>>>()?;
        Tensor::from_vec(data, shape, device)
    } else {
        // XXX: We need to specify `T` here, otherwise the compiler will infer u8 because of the following cast
        // Making this vector too small to fit a full f16/f32/f64 weights, resulting in out-of-bounds access
        let mut c: Vec<T> = Vec::with_capacity(elem_count);
        // SAFETY: We just created c, so the allocated memory is necessarily
        // contiguous and non overlapping with the view's data.
        // We're downgrading the `c` pointer from T to u8, which removes alignment
        // constraints.
        unsafe {
            std::ptr::copy_nonoverlapping(data.as_ptr(), c.as_mut_ptr() as *mut u8, data.len());
            c.set_len(elem_count)
        }
        let c = c.into_iter().map(conv).collect::<Result<Vec<_>>>()?;
        Tensor::from_vec(c, shape, device)
    }
}

fn convert_with_cast_<T: Sized + Copy, U: WithDType, F: Fn(T) -> Result<U>>(
    view: &st::TensorView<'_>,
    device: &Device,
    conv: F,
) -> Result<Tensor> {
    convert_slice_with_cast::<T, U, F>(view.data(), view.shape(), device, conv)
}

fn convert_<T: WithDType>(view: &st::TensorView<'_>, device: &Device) -> Result<Tensor> {
    convert_slice::<T>(view.data(), view.shape(), device)
}

pub trait Load {
    fn load(&self, device: &Device, dtype: Option<DType>) -> Result<Tensor>;
}

impl Load for st::TensorView<'_> {
    fn load(&self, device: &Device, dtype: Option<DType>) -> Result<Tensor> {
        convert(self, device, dtype)
    }
}

fn convert(
    view: &st::TensorView<'_>,
    device: &Device,
    cast_dtype: Option<DType>,
) -> Result<Tensor> {
    match (view.dtype(), cast_dtype) {
        (st::Dtype::BF16, Some(DType::F16)) => {
            let conv = |x: half::bf16| Ok(half::f16::from_f32(x.to_f32()));
            convert_with_cast_::<half::bf16, half::f16, _>(view, device, conv)
        }
        (st::Dtype::BF16, Some(DType::F32)) => {
            let conv = |x: half::bf16| Ok(x.to_f32());
            convert_with_cast_::<half::bf16, f32, _>(view, device, conv)
        }
        (st::Dtype::F16, Some(DType::BF16)) => {
            let conv = |x: half::f16| Ok(half::bf16::from_f32(x.to_f32()));
            convert_with_cast_::<half::f16, half::bf16, _>(view, device, conv)
        }
        (st::Dtype::F16, Some(DType::F32)) => {
            let conv = |x: half::f16| Ok(x.to_f32());
            convert_with_cast_::<half::f16, f32, _>(view, device, conv)
        }
        (st::Dtype::F32, Some(DType::BF16)) => {
            let conv = |x: f32| Ok(half::bf16::from_f32(x));
            convert_with_cast_::<f32, half::bf16, _>(view, device, conv)
        }
        (st::Dtype::F32, Some(DType::F16)) => {
            let conv = |x: f32| Ok(half::f16::from_f32(x));
            convert_with_cast_::<f32, half::f16, _>(view, device, conv)
        }

        (st::Dtype::U8, _) => convert_::<u8>(view, device),
        (st::Dtype::U16, _) => {
            let conv = |x| Ok(u32::from(x));
            convert_with_cast_::<u16, u32, _>(view, device, conv)
        }
        (st::Dtype::U32, _) => convert_::<u32>(view, device),
        (st::Dtype::I16, _) => convert_::<i16>(view, device),
        (st::Dtype::I32, _) => convert_::<i32>(view, device),
        (st::Dtype::I64, _) => convert_::<i64>(view, device),
        (st::Dtype::BF16, None | Some(DType::BF16)) => convert_::<half::bf16>(view, device),
        (st::Dtype::F16, None | Some(DType::F16)) => convert_::<half::f16>(view, device),
        (st::Dtype::F32, _) => convert_::<f32>(view, device),
        (st::Dtype::F64, _) => convert_::<f64>(view, device),
        (st::Dtype::F8_E4M3, _) => convert_::<F8E4M3>(view, device),
        (st::Dtype::F6_E2M3, _)
        | (st::Dtype::F6_E3M2, _)
        | (st::Dtype::F4, _)
        | (st::Dtype::F8_E8M0, _) => {
            // For dummy types, we need to handle loading by creating a dummy tensor
            // Since these types don't have actual data representation, we'll create
            // a tensor that indicates it's a dummy type
            convert_dummy(view, device)
        }
        (dtype, _) => Err(Error::UnsupportedSafeTensorDtype(dtype)),
    }
}

fn convert_dummy(view: &st::TensorView<'_>, device: &Device) -> Result<Tensor> {
    // For dummy types, we'll create the appropriate storage variant that preserves
    // both the raw data and the correct dtype
    let (dtype, _dtype_name) = match view.dtype() {
        st::Dtype::F6_E2M3 => (DType::F6E2M3, "F6_E2M3 (MX6)"),
        st::Dtype::F6_E3M2 => (DType::F6E3M2, "F6_E3M2 (MX6)"),
        st::Dtype::F4 => (DType::F4, "F4 (MX4)"),
        st::Dtype::F8_E8M0 => (DType::F8E8M0, "F8_E8M0"),
        _ => unreachable!("convert_dummy called with non-dummy dtype"),
    };

    // Load the raw bytes
    let data = view.data();
    let shape = view.shape();

    // Create storage with the appropriate dummy type variant
    let storage = match device {
        Device::Cpu => {
            let cpu_storage = match dtype {
                DType::F6E2M3 => hanzo_ml::cpu_backend::CpuStorage::F6E2M3(data.to_vec()),
                DType::F6E3M2 => hanzo_ml::cpu_backend::CpuStorage::F6E3M2(data.to_vec()),
                DType::F4 => hanzo_ml::cpu_backend::CpuStorage::F4(data.to_vec()),
                DType::F8E8M0 => hanzo_ml::cpu_backend::CpuStorage::F8E8M0(data.to_vec()),
                _ => unreachable!(),
            };
            Storage::Cpu(cpu_storage)
        }
        #[cfg(feature = "rocm")]
        Device::Rocm(_) => {
            hanzo_ml::bail!("dummy MX dtypes (F4/F6/F8) are not supported on rocm yet")
        }
        #[cfg(feature = "vulkan")]
        Device::Vulkan(_) => {
            hanzo_ml::bail!("dummy MX dtypes (F4/F6/F8) are not supported on vulkan yet")
        }
        #[cfg(feature = "wgpu")]
        Device::Wgpu(_) => {
            hanzo_ml::bail!("dummy MX dtypes (F4/F6/F8) are not supported on wgpu yet")
        }
        #[cfg(feature = "cuda")]
        Device::Cuda(device) => {
            let mut slice = unsafe { device.alloc::<u8>(data.len())? };
            device.memcpy_htod(data, &mut slice)?;

            let slice = match dtype {
                DType::F6E2M3 => hanzo_ml::cuda_backend::CudaStorageSlice::F6E2M3(slice),
                DType::F6E3M2 => hanzo_ml::cuda_backend::CudaStorageSlice::F6E3M2(slice),
                DType::F4 => hanzo_ml::cuda_backend::CudaStorageSlice::F4(slice),
                DType::F8E8M0 => hanzo_ml::cuda_backend::CudaStorageSlice::F8E8M0(slice),
                _ => unreachable!(),
            };
            let storage = hanzo_ml::cuda_backend::CudaStorage {
                slice,
                device: device.clone(),
            };
            Storage::Cuda(storage)
        }
        #[cfg(not(feature = "cuda"))]
        Device::Cuda(_) => {
            return Err(Error::Msg("CUDA support not compiled".to_string()));
        }
        #[cfg(feature = "metal")]
        Device::Metal(device) => {
            let buffer = device.new_buffer_with_data(data)?;

            let storage = hanzo_ml::metal_backend::MetalStorage::new(
                buffer,
                device.clone(),
                data.len(),
                dtype,
            );
            Storage::Metal(storage)
        }
        #[cfg(not(feature = "metal"))]
        Device::Metal(_) => {
            return Err(Error::Msg("Metal support not compiled".to_string()));
        }
    };

    Ok(Tensor::from((storage, shape)))
}

#[derive(yoke::Yokeable)]
struct SafeTensors_<'a>(SafeTensors<'a>);

type SharedSafeTensorsShard = Arc<yoke::Yoke<SafeTensors_<'static>, memmap2::Mmap>>;

/// Minimum aggregate mapped shard size before spawning background OS page-in prefetch.
#[cfg(unix)]
const MIN_PREFETCH_BYTES: usize = 4 * 1024 * 1024;

/// Chunk size for incremental `MADV_WILLNEED` prefetch so dropping `MmapedSafetensors`
/// cancels remaining read-ahead promptly without pinning the mapping.
#[cfg(unix)]
const PREFETCH_CHUNK_BYTES: usize = 64 * 1024 * 1024;

fn content_dedup_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        matches!(
            std::env::var("HANZO_RESIDENT_CONTENT_DEDUP").as_deref(),
            Ok("1" | "true" | "TRUE" | "yes" | "YES")
        )
    })
}

#[cfg(unix)]
fn mmap_prefetch_disabled() -> bool {
    static DISABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *DISABLED.get_or_init(|| {
        matches!(
            std::env::var("HANZO_NO_MMAP_PREFETCH").as_deref(),
            Ok("1" | "true" | "TRUE" | "yes" | "YES")
        )
    })
}

/// Kick off bounded, cancellation-safe background OS page-in (`MADV_WILLNEED`) so NVMe DMA
/// overlaps with header parsing, embeddings, and parallel layer construction.
///
/// Uses `Weak` handles so the thread exits immediately once `MmapedSafetensors` is dropped.
#[cfg(unix)]
fn spawn_mmap_prefetch(shards: &[SharedSafeTensorsShard]) {
    if mmap_prefetch_disabled() {
        return;
    }
    let total_bytes: usize = shards
        .iter()
        .map(|s| s.backing_cart().len())
        .fold(0usize, usize::saturating_add);
    if total_bytes < MIN_PREFETCH_BYTES {
        return;
    }
    let weak_shards: Vec<std::sync::Weak<yoke::Yoke<SafeTensors_<'static>, memmap2::Mmap>>> =
        shards.iter().map(Arc::downgrade).collect();
    let _ = std::thread::Builder::new()
        .name("safetensors-prefetch".into())
        .spawn(move || {
            for weak in weak_shards {
                let len = match weak.upgrade() {
                    Some(shard) => shard.backing_cart().len(),
                    None => return,
                };
                let mut offset = 0usize;
                while offset < len {
                    let Some(shard) = weak.upgrade() else {
                        return;
                    };
                    let chunk = (len - offset).min(PREFETCH_CHUNK_BYTES);
                    let _ =
                        shard
                            .backing_cart()
                            .advise_range(memmap2::Advice::WillNeed, offset, chunk);
                    drop(shard);
                    offset += chunk;
                }
            }
        });
}

#[cfg(not(unix))]
fn spawn_mmap_prefetch(_shards: &[SharedSafeTensorsShard]) {}

pub struct MmapedSafetensors {
    safetensors: Vec<SharedSafeTensorsShard>,
    routing: Option<HashMap<String, usize>>,
    /// The key each mapped file's weights are shared under on a device: its measured SHA-256 when
    /// it was measured, else its inode, length, modification and change times.
    identity: Vec<Option<hanzo_ml::resident::FileId>>,
    /// The pin each mapped file came from, when it was measured; held while the mapping is.
    pins: Vec<Option<Arc<crate::pinned::Pinned>>>,
}

impl MmapedSafetensors {
    /// Creates a wrapper around a memory mapped file and deserialize the safetensors header.
    ///
    /// # Safety
    ///
    /// The unsafe is inherited from [`memmap2::MmapOptions`].
    pub unsafe fn new<P: AsRef<Path>>(p: P) -> Result<Self> {
        let p = p.as_ref();
        let (file, pin) = crate::pinned::open_pinned(p).map_err(|e| Error::from(e).with_path(p))?;
        let id = crate::pinned::resident_of(pin.as_deref(), &file);
        let file = memmap2::MmapOptions::new()
            .map(&file)
            .map_err(|e| Error::from(e).with_path(p))?;
        let safetensors = Arc::new(
            yoke::Yoke::<SafeTensors_<'static>, memmap2::Mmap>::try_attach_to_cart(
                file,
                |data: &[u8]| {
                    let st = safetensors::SafeTensors::deserialize(data)
                        .map_err(|e| Error::from(e).with_path(p))?;
                    Ok::<_, Error>(SafeTensors_(st))
                },
            )?,
        );
        let shards = vec![safetensors];
        spawn_mmap_prefetch(&shards);
        Ok(Self {
            safetensors: shards,
            routing: None,
            identity: vec![id],
            pins: vec![pin],
        })
    }

    /// Read optional sibling `model.safetensors.index.json` `weight_map` when all shards live in
    /// the same directory so duplicate tensors across shards (such as `ngram_embedding.weight_scale`
    /// appearing in both shard 1 and shard 6) deterministically resolve to their indexed owner.
    fn read_sibling_weight_map<P: AsRef<Path>>(paths: &[P]) -> Option<HashMap<String, String>> {
        let dir = paths.first()?.as_ref().parent()?;
        if !paths.iter().all(|p| p.as_ref().parent() == Some(dir)) {
            return None;
        }
        let idx_path = dir.join("model.safetensors.index.json");
        let bytes = crate::pinned::read(&idx_path).ok()?;
        let val: serde_json::Value = serde_json::from_slice(&bytes).ok()?;
        let wm = val.get("weight_map")?.as_object()?;
        Some(
            wm.iter()
                .filter_map(|(k, v)| Some((k.clone(), v.as_str()?.to_string())))
                .collect(),
        )
    }

    /// Creates a wrapper around multiple memory mapped file and deserialize the safetensors headers.
    ///
    /// When a tensor name appears in multiple files:
    /// - If a sibling `model.safetensors.index.json` designates an owner shard present in `paths`,
    ///   that indexed owner shard is selected deterministically and a warning is logged for the
    ///   redundant copy.
    /// - Otherwise, the last entry in `paths` wins (preserving overlay semantics).
    ///
    /// # Safety
    ///
    /// The unsafe is inherited from [`memmap2::MmapOptions`].
    pub unsafe fn multi<P: AsRef<Path>>(paths: &[P]) -> Result<Self> {
        let mut routing: HashMap<String, usize> = HashMap::new();
        let mut safetensors = Vec::with_capacity(paths.len());
        let mut identity = Vec::with_capacity(paths.len());
        let mut pins = Vec::with_capacity(paths.len());
        let weight_map = Self::read_sibling_weight_map(paths);
        let file_names: Vec<Option<String>> = paths
            .iter()
            .map(|p| {
                p.as_ref()
                    .file_name()
                    .map(|n| n.to_string_lossy().into_owned())
            })
            .collect();
        for (index, p) in paths.iter().enumerate() {
            let p = p.as_ref();
            let (file, pin) =
                crate::pinned::open_pinned(p).map_err(|e| Error::from(e).with_path(p))?;
            identity.push(crate::pinned::resident_of(pin.as_deref(), &file));
            pins.push(pin);
            let file = memmap2::MmapOptions::new()
                .map(&file)
                .map_err(|e| Error::from(e).with_path(p))?;
            let data = Arc::new(
                yoke::Yoke::<SafeTensors_<'static>, memmap2::Mmap>::try_attach_to_cart(
                    file,
                    |data: &[u8]| {
                        let st = safetensors::SafeTensors::deserialize(data)
                            .map_err(|e| Error::from(e).with_path(p))?;
                        Ok::<_, Error>(SafeTensors_(st))
                    },
                )?,
            );
            for k in data.get().0.names() {
                let k_str = k.to_string();
                if let Some(&prev_idx) = routing.get(&k_str) {
                    if let Some(owner) = weight_map.as_ref().and_then(|wm| wm.get(&k_str)) {
                        let prev_name = file_names[prev_idx].as_deref().unwrap_or("<unknown>");
                        let curr_name = file_names[index].as_deref().unwrap_or("<unknown>");
                        let prev_is_owner = prev_name == owner.as_str();
                        let curr_is_owner = curr_name == owner.as_str();
                        if prev_is_owner && !curr_is_owner {
                            tracing::warn!(
                                tensor = %k_str,
                                owner = %owner,
                                duplicate_shard = %curr_name,
                                "ignoring duplicate safetensors entry outside indexed owner shard"
                            );
                            continue;
                        }
                        if curr_is_owner && !prev_is_owner {
                            tracing::warn!(
                                tensor = %k_str,
                                owner = %owner,
                                duplicate_shard = %prev_name,
                                "selecting indexed owner shard over earlier duplicate safetensors entry"
                            );
                        }
                    }
                }
                routing.insert(k_str, index);
            }
            safetensors.push(data)
        }
        spawn_mmap_prefetch(&safetensors);
        Ok(Self {
            safetensors,
            routing: Some(routing),
            identity,
            pins,
        })
    }

    /// Load `name` onto `dev`. Non-CPU weights already resident for another co-loaded model (same
    /// file key + tensor name, the key being the measured SHA-256 of the file, or identical
    /// blake3 payload bytes when `HANZO_RESIDENT_CONTENT_DEDUP=1` or no key exists) are shared weakly and
    /// single-flight through `hanzo_ml::resident::dense()`. CPU loads bypass the registry so
    /// transient host staging tensors are never retained.
    pub fn load(&self, name: &str, dev: &Device, dtype: Option<DType>) -> Result<Tensor> {
        use hanzo_ml::resident::{content, dense, Identity, Meta};
        let view = self.get(name)?;
        let shard = match &self.routing {
            None => 0,
            Some(r) => r.get(name).copied().unwrap_or(0),
        };
        let pin = self.pins[shard].as_deref();
        // A shard that changed since it was measured is never read, keyed or shared under the
        // digest that was measured.
        if let Some(pin) = pin {
            pin.unmodified().map_err(Error::from)?;
        }
        let Some(dtype) = dtype else {
            return view.load(dev, None);
        };
        let fast = self.identity[shard].map(|file| Identity::Named {
            file,
            name: name.to_string(),
        });
        let meta = Meta::new(dtype, view.shape(), dev);
        let use_content_hash = fast.is_none() || content_dedup_enabled();
        let tensor = dense().share_gpu(
            dev,
            fast,
            meta,
            || {
                if use_content_hash {
                    Ok(Some(content(view.data())))
                } else {
                    Ok(None)
                }
            },
            || view.load(dev, Some(dtype)),
        )?;
        if let Some(pin) = pin {
            pin.unmodified().map_err(Error::from)?;
        }
        Ok(tensor)
    }

    pub fn tensors(&self) -> Vec<(String, st::TensorView<'_>)> {
        let mut tensors = vec![];
        for (idx, safetensors) in self.safetensors.iter().enumerate() {
            for (name, view) in safetensors.get().0.tensors() {
                if let Some(routing) = &self.routing {
                    if routing.get(&name) != Some(&idx) {
                        continue;
                    }
                }
                tensors.push((name, view));
            }
        }
        tensors
    }

    pub fn get(&self, name: &str) -> Result<st::TensorView<'_>> {
        let index = match &self.routing {
            None => 0,
            Some(routing) => {
                let index = routing.get(name).ok_or_else(|| {
                    Error::CannotFindTensor {
                        path: name.to_string(),
                    }
                    .bt()
                })?;
                *index
            }
        };
        Ok(self.safetensors[index].get().0.tensor(name)?)
    }
}

impl SimpleBackend for MmapedSafetensors {
    fn get(
        &self,
        s: Shape,
        name: &str,
        _: hanzo_nn::Init,
        dtype: DType,
        dev: &Device,
    ) -> Result<Tensor> {
        let tensor = self.get_unchecked(name, dtype, dev)?;
        if tensor.shape() != &s {
            Err(hanzo_ml::Error::UnexpectedShape {
                msg: format!("shape mismatch for {name}"),
                expected: s,
                got: tensor.shape().clone(),
            }
            .bt())?
        }
        Ok(tensor)
    }

    fn get_unchecked(&self, name: &str, dtype: DType, dev: &Device) -> Result<Tensor> {
        self.load(name, dev, Some(dtype))
    }

    fn contains_tensor(&self, name: &str) -> bool {
        self.get(name).is_ok()
    }
}

pub enum ShardedSafeTensors {
    Sharded {
        b: MmapedSafetensors,
        make_dummy_regexes: Option<Arc<Vec<Regex>>>,
        predicate: Arc<dyn Fn(String) -> bool + Send + Sync + 'static>,
    },
    SimpleBackend {
        b: Box<dyn SimpleBackend + 'static>,
        make_dummy_regexes: Option<Arc<Vec<Regex>>>,
    },
}

pub type ShardedVarBuilder = VarBuilderArgs<'static, ShardedSafeTensors>;

pub fn full_tensor_name(vb: &ShardedVarBuilder, name: &str) -> String {
    let prefix = vb.prefix();
    if prefix.is_empty() {
        name.to_string()
    } else {
        format!("{prefix}.{name}")
    }
}

pub fn is_uqff_dummy_tensor(vb: &ShardedVarBuilder, name: &str) -> bool {
    let path = full_tensor_name(vb, name);
    vb.root()
        .contains_tensor(&format!("{UQFF_DUMMY_TENSOR_MARKER}.{path}"))
}

impl ShardedSafeTensors {
    /// Initializes a `VarBuilder` that retrieves tensors stored in a collection of safetensors
    /// files and make them usable in a sharded way.
    ///
    /// - If `regexes` is specified, this will be used in `make_dummy_predicate` based on `.any`
    /// - Only include keys for which predicate evaluates to true.
    ///
    /// # Safety
    ///
    /// The unsafe is inherited from [`memmap2::MmapOptions`].
    pub unsafe fn sharded<P: AsRef<std::path::Path>>(
        paths: &[P],
        dtype: DType,
        dev: &Device,
        make_dummy_regexes: Option<Arc<Vec<Regex>>>,
        predicate: Arc<dyn Fn(String) -> bool + Send + Sync + 'static>,
    ) -> Result<ShardedVarBuilder> {
        let tensors = MmapedSafetensors::multi(paths)?;
        let backend = ShardedSafeTensors::Sharded {
            b: tensors,
            make_dummy_regexes,
            predicate,
        };
        Ok(VarBuilderArgs::new_with_args(backend, dtype, dev))
    }
}

impl ShardedSafeTensors {
    pub fn wrap(
        backend: Box<dyn SimpleBackend + 'static>,
        dtype: DType,
        dev: Device,
    ) -> ShardedVarBuilder {
        Self::wrap_with_dummy_regexes(backend, dtype, dev, None)
    }

    pub fn wrap_with_dummy_regexes(
        backend: Box<dyn SimpleBackend + 'static>,
        dtype: DType,
        dev: Device,
        make_dummy_regexes: Option<Arc<Vec<Regex>>>,
    ) -> ShardedVarBuilder {
        VarBuilderArgs::new_with_args(
            Self::SimpleBackend {
                b: backend,
                make_dummy_regexes,
            },
            dtype,
            &dev,
        )
    }
}

#[derive(Debug, Clone, Copy, Eq, PartialEq)]
pub enum Shard {
    Simple {
        dim: usize,
        rank: usize,
        world_size: usize,
    },
    Offset {
        dim: usize,
        offset: usize,
        len: usize,
    },
}

impl Shard {
    pub fn apply_to(&self, tensor: &Tensor) -> Result<Tensor> {
        match *self {
            Shard::Simple {
                dim,
                rank,
                world_size,
            } => {
                let size = tensor.dim(dim)?;
                let shape = tensor.dims().to_vec();

                if size % world_size != 0 {
                    return Err(Error::ShapeMismatchSplit {
                        shape: shape.into(),
                        dim,
                        n_parts: world_size,
                    });
                }
                let block_size = size / world_size;
                let start = rank * block_size;
                let stop = (rank + 1) * block_size;

                if dim == 0 {
                    tensor.i(start..stop)
                } else if dim == 1 {
                    tensor.i((.., start..stop))
                } else if dim == 2 {
                    tensor.i((.., .., start..stop))
                } else {
                    hanzo_ml::bail!("Got sharded on dimensions != 0 or 1 or 2")
                }
            }
            Shard::Offset { dim, offset, len } => {
                let start = offset;
                let stop = start + len;

                if dim == 0 {
                    tensor.i(start..stop)
                } else if dim == 1 {
                    tensor.i((.., start..stop))
                } else if dim == 2 {
                    tensor.i((.., .., start..stop))
                } else {
                    hanzo_ml::bail!("Got sharded on dimensions != 0 or 1 or 2")
                }
            }
        }
    }
}

impl Default for Shard {
    fn default() -> Self {
        Self::Simple {
            dim: 0,
            rank: 0,
            world_size: 1,
        }
    }
}

/// Get part of a tensor, typically used to do Tensor Parallelism sharding.
///
/// If the tensor is of size (1024, 1024).
///
/// `dim` corresponds to the dimension to slice into
/// `rank` is the rank of the current process
/// `world_size` is the total number of ranks in the process group
///
/// `get_sharded("tensor", 0, 0, 2)` means `tensor.i((..512))`
/// `get_sharded("tensor", 0, 1, 2)` means `tensor.i((512..))`
/// `get_sharded("tensor", 1, 0, 2)` means `tensor.i((.., ..512))`
impl Backend for ShardedSafeTensors {
    type Hints = Shard;

    fn get(
        &self,
        target_shape: Shape,
        path: &str,
        h: Self::Hints,
        dtype: DType,
        dev: &Device,
    ) -> Result<Tensor> {
        if let Shard::Simple { world_size: 1, .. } = &h {
            // There is no sharding to be applied here so we use the default backend to speed
            // things up.
            match self {
                Self::Sharded {
                    b,
                    make_dummy_regexes,
                    predicate,
                } => {
                    if let Some(make_dummy_regexes) = make_dummy_regexes {
                        if make_dummy_regexes.iter().any(|x| x.is_match(path)) {
                            return Err(Error::CannotFindTensor {
                                path: path.to_string(),
                            });
                        }
                    }
                    let should_include = predicate(path.to_string());
                    if !should_include {
                        return Err(Error::CannotFindTensor {
                            path: path.to_string(),
                        });
                    }

                    return SimpleBackend::get(
                        b,
                        target_shape,
                        path,
                        Default::default(),
                        dtype,
                        dev,
                    );
                }
                Self::SimpleBackend { b, .. } => {
                    return SimpleBackend::get(
                        b.as_ref(),
                        target_shape,
                        path,
                        Default::default(),
                        dtype,
                        dev,
                    )
                }
            }
        }

        let result = match h {
            Shard::Simple {
                dim,
                rank,
                world_size,
            } => {
                match self {
                    Self::Sharded {
                        b,
                        make_dummy_regexes,
                        predicate,
                    } => {
                        use safetensors::slice::IndexOp;

                        if let Some(make_dummy_regexes) = make_dummy_regexes {
                            if make_dummy_regexes.iter().any(|x| x.is_match(path)) {
                                return Err(Error::CannotFindTensor {
                                    path: path.to_string(),
                                });
                            }
                        }
                        let should_include = predicate(path.to_string());
                        if !should_include {
                            return Err(Error::CannotFindTensor {
                                path: path.to_string(),
                            });
                        }

                        let view = b.get(path)?;
                        let view_dtype = view.dtype();
                        let mut shape = view.shape().to_vec();
                        let size = shape[dim];

                        if size % world_size != 0 {
                            return Err(Error::ShapeMismatchSplit {
                                shape: shape.into(),
                                dim,
                                n_parts: world_size,
                            });
                        }
                        let block_size = size / world_size;
                        let start = rank * block_size;
                        let stop = (rank + 1) * block_size;

                        // Everything is expressed in tensor dimension
                        // bytes offsets is handled automatically for safetensors.

                        let iterator = if dim == 0 {
                            view.slice(start..stop).map_err(|_| {
                                Error::Msg(format!(
                                    "Cannot slice tensor {path} ({shape:?} along dim {dim} with {start}..{stop}"
                                ))
                            })?
                        } else if dim == 1 {
                            view.slice((.., start..stop)).map_err(|_| {
                                Error::Msg(format!(
                                    "Cannot slice tensor {path} ({shape:?} along dim {dim} with {start}..{stop}"
                                ))
                            })?
                        } else if dim == 2 {
                            view.slice((.., .., start..stop)).map_err(|_| {
                                Error::Msg(format!(
                                    "Cannot slice tensor {path} ({shape:?} along dim {dim} with {start}..{stop}"
                                ))
                            })?
                        } else {
                            hanzo_ml::bail!("Got sharded on dimensions != 0 or 1 or 2")
                        };

                        shape[dim] = block_size;

                        let view_dtype: DType = view_dtype.try_into()?;
                        let raw: Vec<u8> = iterator.into_iter().flatten().cloned().collect();
                        Tensor::from_raw_buffer(&raw, view_dtype, &shape, dev)?.to_dtype(dtype)?
                    }
                    Self::SimpleBackend { b, .. } => {
                        let tensor = b.get(target_shape, path, Default::default(), dtype, dev)?;
                        h.apply_to(&tensor)?
                    }
                }
            }
            Shard::Offset { dim, offset, len } => {
                match self {
                    Self::Sharded {
                        b,
                        make_dummy_regexes,
                        predicate,
                    } => {
                        use safetensors::slice::IndexOp;

                        if let Some(make_dummy_regexes) = make_dummy_regexes {
                            if make_dummy_regexes.iter().any(|x| x.is_match(path)) {
                                return Err(Error::CannotFindTensor {
                                    path: path.to_string(),
                                });
                            }
                        }
                        let should_include = predicate(path.to_string());
                        if !should_include {
                            return Err(Error::CannotFindTensor {
                                path: path.to_string(),
                            });
                        }

                        let view = b.get(path)?;
                        let view_dtype = view.dtype();
                        let mut shape = view.shape().to_vec();

                        let start = offset;
                        let stop = start + len;

                        // Everything is expressed in tensor dimension
                        // bytes offsets is handled automatically for safetensors.

                        let iterator = if dim == 0 {
                            view.slice(start..stop).map_err(|_| {
                                Error::Msg(format!(
                                    "Cannot slice tensor {path} ({shape:?} along dim {dim} with {start}..{stop}"
                                ))
                            })?
                        } else if dim == 1 {
                            view.slice((.., start..stop)).map_err(|_| {
                                Error::Msg(format!(
                                    "Cannot slice tensor {path} ({shape:?} along dim {dim} with {start}..{stop}"
                                ))
                            })?
                        } else if dim == 2 {
                            view.slice((.., .., start..stop)).map_err(|_| {
                                Error::Msg(format!(
                                    "Cannot slice tensor {path} ({shape:?} along dim {dim} with {start}..{stop}"
                                ))
                            })?
                        } else {
                            hanzo_ml::bail!("Got sharded on dimensions != 0 or 1 or 2")
                        };

                        shape[dim] = len;

                        let view_dtype: DType = view_dtype.try_into()?;
                        let raw: Vec<u8> = iterator.into_iter().flatten().cloned().collect();
                        Tensor::from_raw_buffer(&raw, view_dtype, &shape, dev)?.to_dtype(dtype)?
                    }
                    Self::SimpleBackend { b, .. } => {
                        let tensor = b.get(target_shape, path, Default::default(), dtype, dev)?;
                        h.apply_to(&tensor)?
                    }
                }
            }
        };

        result.contiguous()
    }

    fn get_unchecked(&self, name: &str, dtype: DType, dev: &Device) -> Result<Tensor> {
        match self {
            Self::Sharded {
                b,
                make_dummy_regexes,
                predicate,
            } => {
                if let Some(make_dummy_regexes) = make_dummy_regexes {
                    if make_dummy_regexes.iter().any(|x| x.is_match(name)) {
                        return Err(Error::CannotFindTensor {
                            path: name.to_string(),
                        });
                    }
                }
                let should_include = predicate(name.to_string());
                if !should_include {
                    return Err(Error::CannotFindTensor {
                        path: name.to_string(),
                    });
                }
                <MmapedSafetensors as SimpleBackend>::get_unchecked(b, name, dtype, dev)
            }
            Self::SimpleBackend { b, .. } => b.as_ref().get_unchecked(name, dtype, dev),
        }
    }

    fn contains_tensor(&self, name: &str) -> bool {
        match self {
            Self::Sharded {
                b,
                make_dummy_regexes,
                predicate,
            } => {
                if let Some(path) = marked_uqff_dummy_tensor(name) {
                    return matches_dummy_regex(make_dummy_regexes, path);
                }
                if let Some(make_dummy_regexes) = make_dummy_regexes {
                    if make_dummy_regexes.iter().any(|x| x.is_match(name)) {
                        return false;
                    }
                }
                let should_include = predicate(name.to_string());
                if !should_include {
                    return false;
                }
                b.get(name).is_ok()
            }
            Self::SimpleBackend {
                b,
                make_dummy_regexes,
            } => {
                if let Some(path) = marked_uqff_dummy_tensor(name) {
                    return matches_dummy_regex(make_dummy_regexes, path);
                }
                b.as_ref().contains_tensor(name)
            }
        }
    }
}

#[cfg(all(test, unix))]
mod resident_tests {
    use super::*;
    use hanzo_ml::resident::{content, dense, file_id, Identity, Meta, Registry};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, Barrier};

    struct TestDir(std::path::PathBuf);

    impl TestDir {
        fn new(label: &str) -> Self {
            static SEQ: AtomicUsize = AtomicUsize::new(0);
            let n = SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "hanzo-safetensors-resident-{label}-{}-{n}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn path(&self) -> &Path {
            &self.0
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn write_tensor(path: &Path, t: &Tensor) -> Result<()> {
        let tensors: HashMap<String, Tensor> = [("w".to_string(), t.clone())].into();
        hanzo_ml::safetensors::save(&tensors, path)
    }

    #[test]
    fn cpu_staging_does_not_enter_dense_registry() -> Result<()> {
        let dir = TestDir::new("cpu-staging");
        let a = dir.path().join("a.safetensors");
        let b = dir.path().join("b.safetensors");
        let dev = Device::Cpu;
        write_tensor(
            &a,
            &Tensor::new(&[1f32, 2., 3., 4.], &dev)?.reshape((2, 2))?,
        )?;
        std::fs::hard_link(&a, &b)?;

        let before = dense().len();
        let (ma, mb) = unsafe { (MmapedSafetensors::new(&a)?, MmapedSafetensors::new(&b)?) };
        let ta = ma.load("w", &dev, Some(DType::F32))?;
        let tb = mb.load("w", &dev, Some(DType::F32))?;
        // GPU-only `share_gpu` must bypass the dense registry on CPU staging loads.
        assert!(!ta.shares_storage(&tb));
        assert_eq!(dense().len(), before);
        assert_eq!(ta.to_vec2::<f32>()?, tb.to_vec2::<f32>()?);
        Ok(())
    }

    #[test]
    fn a_shard_rewritten_in_place_after_it_was_measured_is_refused_and_a_second_load_is_keyed_by_its_new_bytes(
    ) -> Result<()> {
        use std::io::{Seek, SeekFrom, Write};
        let dir = TestDir::new("measured");
        let a = dir.path().join("a.safetensors");
        let dev = Device::Cpu;
        write_tensor(
            &a,
            &Tensor::new(&[1f32, 2., 3., 4.], &dev)?.reshape((2, 2))?,
        )?;
        let pin = crate::pinned::Pinned::open(&a)?;
        pin.set_digest([7; 32]);
        let first = unsafe { MmapedSafetensors::new(&a)? };
        assert_eq!(
            first.identity[0],
            Some(pin.resident()),
            "keyed by what was measured"
        );
        first.load("w", &dev, Some(DType::F32))?;

        // The last byte, in place, with the modification time put back.
        let mtime = std::fs::metadata(&a)?.modified()?;
        std::thread::sleep(std::time::Duration::from_millis(30));
        let mut f = std::fs::OpenOptions::new().write(true).open(&a)?;
        f.seek(SeekFrom::End(-1))?;
        f.write_all(&[0x7F])?;
        f.set_modified(mtime)?;
        drop(f);
        assert!(
            first.load("w", &dev, Some(DType::F32)).is_err(),
            "a shard that is not what was measured is never read"
        );

        let again = crate::pinned::Pinned::open(&a)?;
        again.set_digest([8; 32]);
        let second = unsafe { MmapedSafetensors::new(&a)? };
        assert_ne!(
            second.identity[0], first.identity[0],
            "the second load is another key"
        );
        second.load("w", &dev, Some(DType::F32))?;
        Ok(())
    }

    #[test]
    fn resident_sharing_100_cycles_replace_and_single_flight() -> Result<()> {
        let dir = TestDir::new("resident");
        let a = dir.path().join("a.safetensors");
        let link = dir.path().join("a-link.safetensors");
        let copy = dir.path().join("c.safetensors");
        let dev = Device::Cpu;
        write_tensor(
            &a,
            &Tensor::new(&[1f32, 2., 3., 4.], &dev)?.reshape((2, 2))?,
        )?;
        std::fs::hard_link(&a, &link)?;
        std::fs::copy(&a, &copy)?;

        let reg: Registry<Tensor> = Registry::default();
        let load_from = |p: &Path| -> Result<Tensor> {
            let mm = unsafe { MmapedSafetensors::new(p)? };
            let view = mm.get("w")?;
            let fid = file_id(&std::fs::File::open(p)?);
            let fast = fid.map(|file| Identity::Named {
                file,
                name: "w".into(),
            });
            let meta = Meta::new(DType::F32, view.shape(), &dev);
            reg.share(
                fast,
                meta,
                || Ok(Some(content(view.data()))),
                || view.load(&dev, Some(DType::F32)),
            )
        };

        // Hardlink shares via FileId fast path; distinct copy shares via blake3 content fallback.
        let ta = load_from(&a)?;
        let tl = load_from(&link)?;
        let tc = load_from(&copy)?;
        assert!(ta.shares_storage(&tl));
        assert!(ta.shares_storage(&tc));
        drop((ta, tl, tc));
        assert_eq!(reg.prune(), 0);

        // 100 load/unload cycles leak zero live or dead entries.
        for _ in 0..100 {
            let t1 = load_from(&a)?;
            let t2 = load_from(&link)?;
            assert!(t1.shares_storage(&t2));
            drop((t1, t2));
            assert_eq!(reg.len(), 0);
        }
        assert_eq!(reg.prune(), 0);

        // Checkpoint replacement invalidates cached FileId and content key even while v1 is alive.
        let v1 = load_from(&a)?;
        write_tensor(
            &a,
            &Tensor::new(&[9f32, 8., 7., 6., 5., 4.], &dev)?.reshape((2, 3))?,
        )?;
        let v2 = load_from(&a)?;
        assert!(!v1.shares_storage(&v2));
        assert_eq!(
            v2.to_vec2::<f32>()?,
            vec![vec![9., 8., 7.], vec![6., 5., 4.]]
        );
        drop((v1, v2));
        assert_eq!(reg.prune(), 0);

        // Concurrent single-flight with leader failure recovery.
        let sf = Arc::new(Registry::<Tensor>::default());
        let attempts = Arc::new(AtomicUsize::new(0));
        let barrier = Arc::new(Barrier::new(2));
        let key = Identity::Content([0xAB; 32]);
        let meta = Meta::new(DType::F32, &[2, 2], &dev);
        let (r1, r2) = std::thread::scope(|sc| {
            let spawn = || {
                let sf = Arc::clone(&sf);
                let key = key.clone();
                let meta = meta.clone();
                let attempts = Arc::clone(&attempts);
                let barrier = Arc::clone(&barrier);
                sc.spawn(move || {
                    barrier.wait();
                    sf.share(
                        Some(key),
                        meta,
                        || Ok(None),
                        || {
                            let n = attempts.fetch_add(1, Ordering::SeqCst);
                            std::thread::sleep(std::time::Duration::from_millis(20));
                            if n == 0 {
                                Err(Error::Msg("transient safetensors error".into()))
                            } else {
                                Tensor::ones((2, 2), DType::F32, &Device::Cpu)
                            }
                        },
                    )
                })
            };
            let h1 = spawn();
            let h2 = spawn();
            (h1.join().unwrap(), h2.join().unwrap())
        });
        assert!(r1.is_ok() ^ r2.is_ok());
        assert_eq!(attempts.load(Ordering::SeqCst), 2);
        drop((r1, r2));
        assert_eq!(sf.prune(), 0);
        Ok(())
    }

    #[test]
    fn multi_shard_mmap_and_prefetch_drop_safety() -> Result<()> {
        let dir = TestDir::new("multi-prefetch");
        let s1 = dir.path().join("shard-01.safetensors");
        let s2 = dir.path().join("shard-02.safetensors");
        let dev = Device::Cpu;
        // Write > MIN_PREFETCH_BYTES in shard 1 to exercise the background prefetcher + early drop.
        let big = Tensor::zeros((1024, 1024), DType::F32, &dev)?;
        let small = Tensor::new(&[3f32, 1., 4., 1.], &dev)?.reshape((2, 2))?;
        let m1: HashMap<String, Tensor> = [("big".to_string(), big)].into();
        let m2: HashMap<String, Tensor> = [("small".to_string(), small)].into();
        hanzo_ml::safetensors::save(&m1, &s1)?;
        hanzo_ml::safetensors::save(&m2, &s2)?;

        let mm = unsafe { MmapedSafetensors::multi(&[&s1, &s2])? };
        let t_small = mm.load("small", &dev, Some(DType::F32))?;
        assert_eq!(t_small.to_vec2::<f32>()?, vec![vec![3., 1.], vec![4., 1.]]);
        let t_big = mm.load("big", &dev, Some(DType::F32))?;
        assert_eq!(t_big.dims(), &[1024, 1024]);
        // Drop immediately to verify background prefetch Weak upgrade exits cleanly.
        drop(mm);
        assert!(!content_dedup_enabled());
        Ok(())
    }

    #[test]
    fn multi_shard_deduplicates_ngram_weight_scale_via_index_owner() -> Result<()> {
        let dir = TestDir::new("ngram-dedup");
        let s1 = dir.path().join("model-00001-of-00011.safetensors");
        let s6 = dir.path().join("model-00006-of-00011.safetensors");
        let scale_key =
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale";
        let dev = Device::Cpu;

        let m1: HashMap<String, Tensor> = [(
            scale_key.to_string(),
            Tensor::from_slice(&[0.125f32], &[1], &dev)?,
        )]
        .into();
        let m6: HashMap<String, Tensor> = [
            (
                scale_key.to_string(),
                Tensor::from_slice(&[0.5f32], &[1], &dev)?,
            ),
            (
                "dense.weight".to_string(),
                Tensor::from_slice(&[1.0f32, 2.0f32], &[2], &dev)?,
            ),
        ]
        .into();
        hanzo_ml::safetensors::save(&m1, &s1)?;
        hanzo_ml::safetensors::save(&m6, &s6)?;

        // Without index: last shard wins (overlay semantics), tensors() deduplicates cleanly.
        {
            let mm = unsafe { MmapedSafetensors::multi(&[&s1, &s6])? };
            let names: Vec<String> = mm.tensors().into_iter().map(|(n, _)| n).collect();
            assert_eq!(names.len(), 2, "expected deduplicated tensors: {names:?}");
            let v: Vec<f32> = mm.load(scale_key, &dev, Some(DType::F32))?.to_vec1()?;
            assert_eq!(v, vec![0.5f32]);
        }

        // With sibling model.safetensors.index.json owning shard 1: shard 1 wins deterministically
        // regardless of shard load order, and tensors() yields each key exactly once.
        let idx = serde_json::json!({
            "metadata": { "total_size": 12 },
            "weight_map": {
                scale_key: "model-00001-of-00011.safetensors",
                "dense.weight": "model-00006-of-00011.safetensors",
            }
        });
        std::fs::write(
            dir.path().join("model.safetensors.index.json"),
            serde_json::to_vec(&idx).unwrap(),
        )
        .unwrap();

        for order in [&[&s1, &s6][..], &[&s6, &s1][..]] {
            let mm = unsafe { MmapedSafetensors::multi(order)? };
            let names: Vec<String> = mm.tensors().into_iter().map(|(n, _)| n).collect();
            assert_eq!(names.len(), 2, "expected unique tensors: {names:?}");
            let v: Vec<f32> = mm.load(scale_key, &dev, Some(DType::F32))?.to_vec1()?;
            assert_eq!(v, vec![0.125f32]);
        }
        Ok(())
    }
}
