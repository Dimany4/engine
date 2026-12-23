use std::{collections::HashMap, fs};

use anyhow::Context;
use hanzo_ml::{
    quantized::{
        gguf_file::{self, TensorInfo, Value},
        GgmlDType, QTensor,
    },
    Device, Result,
};
use indexmap::IndexMap;
use tracing::{debug, info};

use crate::DEBUG;

use super::GGUFArchitecture;

/// List of all GgmlDType variants from Hanzo.
/// This should be kept in sync with hanzo_ml::quantized::GgmlDType.
/// If Hanzo adds new dtype variants, add them here to include in error messages.
/// Reference: hanzo-ml/src/quantized/mod.rs in the hanzo-ml repository.
const KNOWN_DTYPES: &[GgmlDType] = &[
    GgmlDType::F32,
    GgmlDType::F16,
    GgmlDType::BF16,
    GgmlDType::Q4_0,
    GgmlDType::Q4_1,
    GgmlDType::Q5_0,
    GgmlDType::Q5_1,
    GgmlDType::Q8_0,
    GgmlDType::Q8_1,
    GgmlDType::Q2K,
    GgmlDType::Q3K,
    GgmlDType::Q4K,
    GgmlDType::Q5K,
    GgmlDType::Q6K,
    GgmlDType::Q8K,
    GgmlDType::Q1_0,
    GgmlDType::Q2_0,
    GgmlDType::PQ2_0,
    GgmlDType::PTQ1_0,
    // Add newer ones here if Hanzo adds more
];

fn get_supported_gguf_dtypes() -> String {
    KNOWN_DTYPES
        .iter()
        .map(|dt| format!("{:?}", dt))
        .collect::<Vec<_>>()
        .join(", ")
}

fn parse_gguf_value(value: &Value) -> String {
    match value {
        Value::Array(vs) => vs
            .iter()
            .map(parse_gguf_value)
            .collect::<Vec<String>>()
            .join(", "),
        Value::Bool(b) => b.to_string(),
        Value::F32(x) => x.to_string(),
        Value::F64(x) => x.to_string(),
        Value::I8(x) => x.to_string(),
        Value::I16(x) => x.to_string(),
        Value::I32(x) => x.to_string(),
        Value::I64(x) => x.to_string(),
        Value::String(x) => x.to_string(),
        Value::U8(x) => x.to_string(),
        Value::U16(x) => x.to_string(),
        Value::U32(x) => x.to_string(),
        Value::U64(x) => x.to_string(),
    }
}

/// Whether a tensor is a routed-expert bank that the streaming cache owns. It must be rank-3 -- the
/// stacked `[n_experts, n, k]` layout every GGUF MoE uses (glm-dsa / deepseek2 / qwen3-moe / glm4-moe)
/// -- AND named `*_exps` (`ffn_{gate,up,down}_exps`). The name guard matters: split-MLA attention
/// weights (`attn_k_b` / `attn_v_b`) are ALSO rank-3 but are dense, always-active, and dequantized
/// whole at load, so rank alone would misclassify them as streamable and break their load.
fn is_routed_expert_bank(name: &str, dims: usize) -> bool {
    dims == 3 && name.contains("_exps")
}

// Internal invariant: contents and readers must be paired.
/// This abstracts the files for a GGUF model and enables multiple files to be used.
pub struct Content<'a, R: std::io::Seek + std::io::Read> {
    contents: Vec<gguf_file::Content>,
    readers: &'a mut [&'a mut R],
    // When non-empty (paired one-per-shard with `contents`), tensor data is read zero-resident-copy
    // from the mmap and uploaded to the device directly, instead of into an owned host Vec. Keeps
    // host RSS bounded when loading multi-GB quantized tensors (e.g. GLM-5.2 IQ1 experts).
    mmaps: Vec<std::sync::Arc<memmap2::Mmap>>,
    // Paired one-per-shard with `contents`: shard file path plus a lazily opened blake3 digest
    // sidecar (`<file>.blake3.json`). Serves disk-streaming of stacked MoE expert banks
    // (`QStorage::Stream`), non-CPU content-hash dedup (`Sidecar` + `read_mmap_shared`), and
    // CPU-only `FileId` mmap sharing (`Content::tensor_shared`) through `hanzo_ml::resident`.
    shards: Vec<(std::path::PathBuf, Option<hanzo_ml::quantized::Sidecar>)>,
    arch: GGUFArchitecture,
    all_metadata: HashMap<String, Value>,
}

impl<'a, R: std::io::Seek + std::io::Read> Content<'a, R> {
    /// Create a `Content` from a set of file readers.
    pub fn from_readers(readers: &'a mut [&'a mut R]) -> Result<Self> {
        Self::from_readers_with_mmaps(readers, Vec::new())
    }

    /// Create a `Content` from file readers paired with optional shard `mmaps`.
    ///
    /// When `mmaps` are supplied, header metadata and tensor tables (including 250K+ tokenizer
    /// strings) are parsed directly from the mapped bytes via `std::io::Cursor` with zero
    /// `read`/`lseek` syscalls. Otherwise each reader is wrapped in a 256 KiB `BufReader` so
    /// unbuffered `File` handles do not issue hundreds of thousands of tiny 8-byte `read()` calls.
    pub fn from_readers_with_mmaps(
        readers: &'a mut [&'a mut R],
        mmaps: Vec<std::sync::Arc<memmap2::Mmap>>,
    ) -> Result<Self> {
        let mut contents = Vec::new();
        let n_readers = readers.len();
        for (i, reader) in readers.iter_mut().enumerate() {
            let parsed = if let Some(mm) = mmaps.get(i) {
                let mut cursor = std::io::Cursor::new(&mm[..]);
                gguf_file::Content::read(&mut cursor)
            } else {
                let mut buffered = std::io::BufReader::with_capacity(256 * 1024, &mut **reader);
                gguf_file::Content::read(&mut buffered)
            };
            match parsed {
                Ok(c) => {
                    contents.push(c);
                }
                Err(e) => {
                    let error_msg = format!("{}", e);
                    if error_msg.contains("unknown dtype for tensor") {
                        {
                            hanzo_ml::bail!(
                                "Critical failure loading model part {}\n\
                                Verify you are using a supported quantization type\n\
                                Supported types: {}\n\
                                Hanzo error: {}",
                                i,
                                get_supported_gguf_dtypes(),
                                e
                            );
                        }
                    }
                    hanzo_ml::bail!(
                        "Critical failure loading model part {}!\n\
                        Check whether your current quantization format is supported: {}",
                        i,
                        e
                    );
                }
            }
        }
        let n_splits = contents
            .iter()
            .filter_map(|ct| {
                ct.metadata
                    .get("split.count")
                    .and_then(|val| val.to_u64().ok())
            })
            .fold(Vec::new(), |mut accum, x| {
                if !accum.contains(&x) {
                    accum.push(x);
                }
                accum
            });
        if n_splits.len() > 1 {
            hanzo_ml::bail!("GGUF files have differing `split.count` values: {n_splits:?}. Perhaps the GGUF files do not match?");
        }
        // Under pipeline parallelism each rank opens only the shards holding its own layer range
        // (plus the metadata shard), so a subset of the declared split count is expected.
        let pp = crate::pipeline_parallel::use_pipeline_parallel();
        #[allow(clippy::cast_possible_truncation)]
        if !n_splits.is_empty() && n_readers != n_splits[0] as usize && !pp {
            hanzo_ml::bail!(
                "Number of GGUF files does not match the number of splits, expected {} files.",
                n_splits[0]
            );
        } else if n_splits.len() == 1 {
            info!(
                "GGUF file has been split into {} shards ({} provided here)",
                n_splits[0], n_readers
            );
        }

        let mut arch = None;
        for ct in &contents {
            if !ct.metadata.contains_key("general.architecture") {
                continue;
            }

            arch = Some(
                ct.metadata
                    .get("general.architecture")
                    .context("Model metadata should have declared an architecture")
                    .and_then(|v| {
                        v.to_string()
                            .context("`general.architecture` must be a string")
                    })
                    .and_then(GGUFArchitecture::from_value)
                    .map_err(hanzo_ml::Error::msg)?,
            );
        }
        let arch = arch.ok_or_else(|| {
            hanzo_ml::Error::Msg("GGUF files must specify `general.architecture`".into())
        })?;

        let mut all_metadata = HashMap::new();
        for content in &contents {
            all_metadata.extend(content.metadata.clone())
        }

        // A file may spell its architecture another way (`GGUFArchitecture::Zen6` reads
        // `zen6`, `zen7` and the pre-standard names). Its metadata is read under our name, so every key lookup sees one spelling.
        let name = arch.to_string();
        if let Some(Value::String(spelled)) = all_metadata.get("general.architecture").cloned() {
            if spelled != name {
                let from = format!("{spelled}.");
                all_metadata = all_metadata
                    .into_iter()
                    .map(|(k, v)| match k.strip_prefix(&from) {
                        Some(rest) => (format!("{name}.{rest}"), v),
                        None => (k, v),
                    })
                    .collect();
                all_metadata.insert("general.architecture".into(), Value::String(name));
            }
        }

        Ok(Self {
            contents,
            readers,
            mmaps,
            shards: Vec::new(),
            arch,
            all_metadata,
        })
    }

    /// Enable mmap-backed tensor reads. `mmaps` must be paired one-per-shard with the readers.
    pub fn set_mmaps(&mut self, mmaps: Vec<std::sync::Arc<memmap2::Mmap>>) {
        debug_assert_eq!(mmaps.len(), self.contents.len());
        self.mmaps = mmaps;
    }

    /// Record per-shard file paths paired one-per-shard with the readers and mmaps. Enables:
    /// - disk-streaming of stacked MoE expert banks when `STREAM_EXPERTS` is enabled,
    /// - non-CPU blake3 content-hash deduplication with `<file>.blake3.json` sidecars, and
    /// - CPU-only `FileId` mmap sharing in [`Self::tensor_shared`] via `hanzo_ml::resident`.
    /// CPU loads through [`Self::tensor`] stay lazy, unhashed, and never enter the registry.
    pub fn set_stream_paths(&mut self, paths: Vec<std::path::PathBuf>) {
        debug_assert_eq!(paths.len(), self.contents.len());
        self.shards = paths.into_iter().map(|p| (p, None)).collect();
    }

    pub fn arch(&self) -> GGUFArchitecture {
        self.arch
    }

    /// Retrieve a tensor info, searching through each content.
    pub fn tensor_info(&self, name: &str) -> Result<&TensorInfo> {
        for ct in &self.contents {
            if let Some(tensor_info) = ct.tensor_infos.get(name) {
                return Ok(tensor_info);
            }
        }
        hanzo_ml::bail!("Cannot find tensor info for {name}")
    }

    /// Sum the on-disk byte size of every tensor whose name starts with `prefix`, across all GGUF
    /// shards. Used by device mapping for architectures whose layers have non-uniform sizes
    /// (e.g. Qwen3.5/3.6 hybrid GDN+attention), where one representative layer can't stand in.
    pub fn tensors_size_in_bytes_with_prefix(&self, prefix: &str) -> usize {
        // When expert streaming is on, the routed-expert banks live on disk behind a bounded LRU cache
        // -- they are NOT resident, so they must not count toward the device-map budget (the same
        // predicate the load path in `tensor()` uses). Otherwise the auto mapper sizes the whole model
        // as resident and rejects a model that streaming exists precisely to run.
        let streaming = hanzo_ml::quantized::expert_stream::enabled();
        let mut total = 0usize;
        for ct in &self.contents {
            for (name, info) in &ct.tensor_infos {
                if name.starts_with(prefix) {
                    if streaming && is_routed_expert_bank(name, info.shape.dims().len()) {
                        continue;
                    }
                    total += info.shape.elem_count() / info.ggml_dtype.block_size()
                        * info.ggml_dtype.type_size();
                }
            }
        }
        total
    }

    /// Retrieve a tensor, searching through each content.
    pub fn tensor(&mut self, name: &str, device: &Device) -> Result<QTensor> {
        for i in 0..self.contents.len() {
            if !self.contents[i].tensor_infos.contains_key(name) {
                continue;
            }
            let offset = self.contents[i].tensor_data_offset;
            // Stream the stacked routed-expert banks from disk when enabled and a shard path is known.
            // The streamed bank is consumed only by `indexed_moe_forward`.
            let is_expert_bank = is_routed_expert_bank(
                name,
                self.contents[i]
                    .tensor_infos
                    .get(name)
                    .unwrap()
                    .shape
                    .dims()
                    .len(),
            );
            if is_expert_bank && hanzo_ml::quantized::expert_stream::enabled() {
                if let Some((path, _)) = self.shards.get(i) {
                    let path = path.clone();
                    return self.contents[i].tensor_stream(&path, name);
                }
            }
            let mmap = self.mmaps.get(i).cloned();
            let tensor_info = self.contents[i].tensor_infos.get(name).unwrap();
            if let (Some(mmap), Some((path, sidecar))) = (&mmap, self.shards.get_mut(i)) {
                if !device.is_cpu() {
                    // A measured file is keyed by its measured SHA-256 and refused once it has
                    // changed; a digest an earlier run left in a sidecar is never trusted for it.
                    let file_id =
                        hanzo_quant::pinned::resident(path).map_err(hanzo_ml::Error::wrap)?;
                    let digest = if hanzo_quant::pinned::pin(path).is_some() {
                        None
                    } else {
                        if sidecar.is_none() {
                            *sidecar = Some(hanzo_ml::quantized::Sidecar::open(path)?);
                        }
                        let sc = sidecar.as_mut().expect("opened above");
                        Some(match sc.get(name) {
                            Some(d) => d,
                            None => {
                                let d = tensor_info.digest(mmap, offset)?;
                                sc.put(name, d);
                                d
                            }
                        })
                    };
                    let qt = tensor_info.read_mmap_shared(mmap, offset, device, file_id, digest)?;
                    advise_uploaded_tensor_dontneed(mmap, offset, tensor_info);
                    return Ok(qt);
                }
            }
            return match mmap {
                Some(mmap) => {
                    let qt = tensor_info.read_mmap(&mmap, offset, device)?;
                    if !device.is_cpu() {
                        advise_uploaded_tensor_dontneed(&mmap, offset, tensor_info);
                    }
                    Ok(qt)
                }
                None => tensor_info.read(&mut *self.readers[i], offset, device),
            };
        }
        hanzo_ml::bail!("Cannot find tensor info for {name}")
    }

    /// Load a tensor by name, sharing backing storage across co-loaded models through
    /// `hanzo_ml::resident::quantized()`:
    /// - On CPU, uses only the O(1) `FileId` fast path, the measured SHA-256 of the file (never
    ///   hashes bytes or opens `.blake3.json` sidecars), ideal for large shared PLE n-gram tables.
    /// - On non-CPU devices, delegates directly to [`Self::tensor`], which uses `FileId` +
    ///   blake3 content-hash fallback via the same single registry.
    pub fn tensor_shared(
        &mut self,
        name: &str,
        device: &Device,
    ) -> Result<std::sync::Arc<QTensor>> {
        use std::sync::Arc;

        if !device.is_cpu() {
            return Ok(Arc::new(self.tensor(name, device)?));
        }

        for i in 0..self.contents.len() {
            if !self.contents[i].tensor_infos.contains_key(name) {
                continue;
            }
            let offset = self.contents[i].tensor_data_offset;
            if let (Some(mmap), Some((path, _))) = (self.mmaps.get(i), self.shards.get(i)) {
                if let Some(file_id) =
                    hanzo_quant::pinned::resident(path).map_err(hanzo_ml::Error::wrap)?
                {
                    let tensor_info = self.contents[i].tensor_infos.get(name).unwrap();
                    let shared =
                        tensor_info.read_mmap_shared(mmap, offset, device, Some(file_id), None)?;
                    return Ok(Arc::new(shared));
                }
            }
            break;
        }

        Ok(Arc::new(self.tensor(name, device)?))
    }

    /// Return the `(mmap, start, end)` byte extent of `name` when the shard is memory-mapped.
    /// Used by demand-paged tables (e.g. `per_layer_token_embd.weight`) to advise `MADV_RANDOM`
    /// without triggering OS sequential read-ahead on startup.
    pub fn tensor_mmap_range(
        &self,
        name: &str,
    ) -> Option<(std::sync::Arc<memmap2::Mmap>, usize, usize)> {
        for (i, ct) in self.contents.iter().enumerate() {
            let Some(info) = ct.tensor_infos.get(name) else {
                continue;
            };
            let mmap = self.mmaps.get(i)?.clone();
            let elems = info.shape.elem_count();
            let blk = info.ggml_dtype.block_size();
            let size_bytes = (elems / blk).checked_mul(info.ggml_dtype.type_size())?;
            let start = ct.tensor_data_offset.checked_add(info.offset)? as usize;
            let end = start.checked_add(size_bytes)?;
            if end <= mmap.len() {
                return Some((mmap, start, end));
            }
            return None;
        }
        None
    }

    /// Check for a tensor, searching through each content.
    pub fn has_tensor(&self, name: &str) -> bool {
        for ct in self.contents.iter() {
            if ct.tensor_infos.contains_key(name) {
                return true;
            }
        }
        false
    }

    /// Print metadata for these contents.
    /// This will also log tensor name, shape and dtype to `hanzo_gguf_tensors.txt` is DEBUG is enabled.
    pub fn print_metadata(&self) -> anyhow::Result<()> {
        // Find the ct with general.architecture
        let mut keys = Vec::new();
        let mut metadatas = Vec::new();
        let mut tensors = Vec::new();
        for ct in &self.contents {
            keys.extend(ct.metadata.keys());
            metadatas.push(&ct.metadata);

            if DEBUG.load(std::sync::atomic::Ordering::Relaxed) {
                for (name, info) in &ct.tensor_infos {
                    tensors.push(format!(
                        "name = `{name}`, shape = {:?}, dtype = {:?}",
                        info.shape.clone(),
                        info.ggml_dtype
                    ));
                }
            }
        }

        debug!("Model config:");
        keys.sort();
        let mut output_keys = IndexMap::new();
        for name in keys {
            if !name.contains("tokenizer") {
                for metadata in &metadatas {
                    if let Some(val) = metadata.get(name) {
                        output_keys.insert(name, parse_gguf_value(val));
                    }
                }
            }
        }
        for (name, val) in output_keys {
            debug!("{name}: {val}");
        }

        if DEBUG.load(std::sync::atomic::Ordering::Relaxed) {
            fs::write(
                "hanzo_gguf_tensors.txt",
                serde_json::to_string_pretty(&tensors).expect("Serialization failed."),
            )?;

            info!("Debug is enabled, wrote the names and information about each tensor to `hanzo_gguf_tensors.txt`.");
        }

        anyhow::Ok(())
    }

    /// Get all metadatas
    pub fn get_metadata(&self) -> &HashMap<String, Value> {
        &self.all_metadata
    }

    /// Declares YaRN context extension by `factor` with the GGUF YaRN keys
    /// for a YaRN checkpoint: `rope.scaling.{type, factor, original_context_length}`, the
    /// original being what the file already declares or else its `context_length`. The model
    /// reads them as it would from the file; they replace any scaling type and factor it
    /// declares.
    pub fn extend_context(&mut self, factor: f32) -> anyhow::Result<()> {
        let arch = self
            .all_metadata
            .get("general.architecture")
            .context("GGUF declares no architecture")?
            .to_string()?
            .clone();
        let key = |name: &str| format!("{arch}.rope.scaling.{name}");
        if !self
            .all_metadata
            .contains_key(&key("original_context_length"))
        {
            let context = self
                .all_metadata
                .get(&format!("{arch}.context_length"))
                .context("GGUF declares no context_length")?
                .to_u64()?;
            self.all_metadata.insert(
                key("original_context_length"),
                Value::U32(u32::try_from(context)?),
            );
        }
        self.all_metadata
            .insert(key("type"), Value::String("yarn".into()));
        self.all_metadata.insert(key("factor"), Value::F32(factor));
        info!("YaRN context extension by {factor}");
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    fn parse(metadata: &[(&str, &Value)]) -> Result<()> {
        let mut buf = Cursor::new(Vec::new());
        gguf_file::write(&mut buf, metadata, &[]).unwrap();
        let mut cur = Cursor::new(buf.into_inner());
        let mut readers = [&mut cur];
        Content::from_readers(&mut readers).map(|_| ())
    }

    #[test]
    fn missing_architecture_is_error_not_panic() {
        let name = Value::String("x".to_string());
        let err = parse(&[("general.name", &name)]).unwrap_err();
        assert!(
            err.to_string().contains("must specify"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn non_string_architecture_is_error_not_panic() {
        let arch = Value::U32(7);
        let err = parse(&[("general.architecture", &arch)]).unwrap_err();
        assert!(
            err.to_string().contains("must be a string"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn unknown_architecture_is_error_not_panic() {
        let arch = Value::String("bogusarch".to_string());
        let err = parse(&[("general.architecture", &arch)]).unwrap_err();
        assert!(
            err.to_string().to_lowercase().contains("architecture"),
            "unexpected error: {err}"
        );
    }

    /// `zen6`, `zen7` and the pre-standard spellings read as one architecture, keys moved under
    /// its internal name.
    #[test]
    fn every_spelling_reads_as_one_architecture() {
        let spellings = ["zen6", "zen7"]
            .into_iter()
            .chain(crate::legacy::spellings::GGUF_ARCHITECTURES);
        for raw_arch in spellings {
            let arch = Value::String(raw_arch.to_string());
            let blocks = Value::U32(48);
            let block_key = format!("{raw_arch}.block_count");
            let kv = [
                ("general.architecture", &arch),
                (block_key.as_str(), &blocks),
            ];
            let mut buf = Cursor::new(Vec::new());
            gguf_file::write(&mut buf, &kv, &[]).unwrap();
            let mut cur = Cursor::new(buf.into_inner());
            let mut readers = [&mut cur];
            let ct = Content::from_readers(&mut readers).unwrap();
            assert!(matches!(ct.arch(), GGUFArchitecture::Zen6), "{raw_arch}");
            let md = ct.get_metadata();
            assert_eq!(md["general.architecture"].to_string().unwrap(), "zen6");
            assert_eq!(md["zen6.block_count"].to_u32().unwrap(), 48);
            assert_eq!(md.len(), 2);
        }
    }

    #[test]
    fn malformed_split_count_does_not_panic() {
        let arch = Value::String("llama".to_string());
        let bad = Value::String("not-a-number".to_string());
        parse(&[("general.architecture", &arch), ("split.count", &bad)])
            .expect("a non-integer split.count must be ignored, not `.unwrap()`-panicked");
    }

    static REGISTRY_TEST_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    struct TestDir(std::path::PathBuf);

    impl TestDir {
        fn new(label: &str) -> Self {
            use std::sync::atomic::{AtomicU64, Ordering};
            static SEQ: AtomicU64 = AtomicU64::new(0);
            let n = SEQ.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "hanzo-gguf-content-{label}-{}-{n}",
                std::process::id()
            ));
            let _ = std::fs::remove_dir_all(&path);
            std::fs::create_dir_all(&path).unwrap();
            Self(path)
        }

        fn path(&self) -> &std::path::Path {
            &self.0
        }
    }

    impl Drop for TestDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn write_gguf_file(path: &std::path::Path, tensors: &[(&str, &QTensor)]) {
        let arch = Value::String("llama".to_string());
        let mut f = std::fs::File::create(path).unwrap();
        gguf_file::write(&mut f, &[("general.architecture", &arch)], tensors).unwrap();
        f.sync_all().unwrap();
    }

    fn open_mmap(path: &std::path::Path) -> (std::fs::File, std::sync::Arc<memmap2::Mmap>) {
        let f = std::fs::File::open(path).unwrap();
        let mm = std::sync::Arc::new(unsafe { memmap2::Mmap::map(&f).unwrap() });
        (f, mm)
    }

    #[test]
    fn dedup_identity_content_hash_shape_dtype_device() {
        let _guard = REGISTRY_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = TestDir::new("identity");
        let dev = Device::Cpu;

        let base = hanzo_ml::Tensor::arange(0f32, 128., &dev)
            .unwrap()
            .reshape((2, 64))
            .unwrap();
        let alt_vals = (&base + 1.0).unwrap();
        let alt_shape = base.reshape((4, 32)).unwrap();

        let q_base = QTensor::quantize(&base, GgmlDType::Q8_0).unwrap();
        let q_alt_vals = QTensor::quantize(&alt_vals, GgmlDType::Q8_0).unwrap();
        let q_alt_shape = QTensor::quantize(&alt_shape, GgmlDType::Q8_0).unwrap();
        let q_alt_dtype = QTensor::quantize(&base, GgmlDType::F32).unwrap();

        let pa = dir.path().join("a.gguf");
        let pb = dir.path().join("b.gguf");
        write_gguf_file(&pa, &[("w", &q_base), ("diff_vals", &q_alt_vals)]);
        write_gguf_file(
            &pb,
            &[
                ("w", &q_base),
                ("diff_shape", &q_alt_shape),
                ("diff_dtype", &q_alt_dtype),
            ],
        );

        let (ca, ma) = gguf_file::Content::read_mmap(&pa).unwrap();
        let (cb, mb) = gguf_file::Content::read_mmap(&pb).unwrap();
        let da = ca.tensor_infos["w"]
            .digest(&ma, ca.tensor_data_offset)
            .unwrap();
        let db = cb.tensor_infos["w"]
            .digest(&mb, cb.tensor_data_offset)
            .unwrap();
        let d_vals = ca.tensor_infos["diff_vals"]
            .digest(&ma, ca.tensor_data_offset)
            .unwrap();
        assert_eq!(da, db);
        assert_ne!(da, d_vals);

        let reg = hanzo_ml::resident::Registry::<hanzo_ml::Tensor>::default();
        let id_same = hanzo_ml::resident::Identity::Content(da);
        let id_diff = hanzo_ml::resident::Identity::Content(d_vals);
        let t_a = reg
            .share(
                None,
                hanzo_ml::resident::Meta::new(GgmlDType::Q8_0, &[2, 64], &dev),
                || Ok(Some(id_same.clone())),
                || Ok(base.clone()),
            )
            .unwrap();
        let t_b = reg
            .share(
                None,
                hanzo_ml::resident::Meta::new(GgmlDType::Q8_0, &[2, 64], &dev),
                || Ok(Some(id_same.clone())),
                || Err(hanzo_ml::Error::Msg("must reuse".into())),
            )
            .unwrap();
        assert_eq!(t_a.id(), t_b.id());

        let t_diff_vals = reg
            .share(
                None,
                hanzo_ml::resident::Meta::new(GgmlDType::Q8_0, &[2, 64], &dev),
                || Ok(Some(id_diff)),
                || Ok(alt_vals.clone()),
            )
            .unwrap();
        let t_diff_shape = reg
            .share(
                None,
                hanzo_ml::resident::Meta::new(GgmlDType::Q8_0, &[4, 32], &dev),
                || Ok(Some(id_same.clone())),
                || Ok(alt_shape.clone()),
            )
            .unwrap();
        let t_diff_dtype = reg
            .share(
                None,
                hanzo_ml::resident::Meta::new(GgmlDType::F32, &[2, 64], &dev),
                || Ok(Some(id_same)),
                || base.copy(),
            )
            .unwrap();
        assert_ne!(t_a.id(), t_diff_vals.id());
        assert_ne!(t_a.id(), t_diff_shape.id());
        assert_ne!(t_a.id(), t_diff_dtype.id());
        drop((
            t_a,
            t_b,
            t_diff_vals,
            t_diff_shape,
            t_diff_dtype,
            base,
            alt_vals,
            alt_shape,
        ));
        assert_eq!(reg.prune(), 0);

        #[cfg(unix)]
        {
            let link = dir.path().join("a-link.gguf");
            std::fs::hard_link(&pa, &link).unwrap();
            let before = hanzo_ml::resident::quantized().len();

            let (mut fa, mma) = open_mmap(&pa);
            let mut ra = [&mut fa];
            let mut cta = Content::from_readers_with_mmaps(&mut ra, vec![mma]).unwrap();
            cta.set_stream_paths(vec![pa.clone()]);

            let (mut fl, mml) = open_mmap(&link);
            let mut rl = [&mut fl];
            let mut ctl = Content::from_readers_with_mmaps(&mut rl, vec![mml]).unwrap();
            ctl.set_stream_paths(vec![link.clone()]);

            let (mut fb, mmb) = open_mmap(&pb);
            let mut rb = [&mut fb];
            let mut ctb = Content::from_readers_with_mmaps(&mut rb, vec![mmb]).unwrap();
            ctb.set_stream_paths(vec![pb.clone()]);

            let s1 = cta.tensor_shared("w", &dev).unwrap();
            let s2 = ctl.tensor_shared("w", &dev).unwrap();
            let s3 = ctb.tensor_shared("w", &dev).unwrap();
            assert!(s1.shares_storage(&s2));
            assert!(!s1.shares_storage(&s3));
            assert_eq!(hanzo_ml::resident::quantized().len(), before + 2);

            drop((s1, s2, s3));
            assert_eq!(hanzo_ml::resident::quantized().len(), before);
        }
    }

    #[test]
    fn unload_releases_weak_refs_over_100_cycles() {
        let _guard = REGISTRY_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = TestDir::new("100cycles");
        let dev = Device::Cpu;
        let t = hanzo_ml::Tensor::arange(0f32, 64., &dev)
            .unwrap()
            .reshape((2, 32))
            .unwrap();
        let qt = QTensor::quantize(&t, GgmlDType::Q8_0).unwrap();
        let path = dir.path().join("model.gguf");
        write_gguf_file(&path, &[("w", &qt)]);

        let before = hanzo_ml::resident::quantized().len();

        for _ in 0..100 {
            let (mut f1, mm1) = open_mmap(&path);
            let mut r1 = [&mut f1];
            let mut ct1 = Content::from_readers_with_mmaps(&mut r1, vec![mm1]).unwrap();
            ct1.set_stream_paths(vec![path.clone()]);

            let (mut f2, mm2) = open_mmap(&path);
            let mut r2 = [&mut f2];
            let mut ct2 = Content::from_readers_with_mmaps(&mut r2, vec![mm2]).unwrap();
            ct2.set_stream_paths(vec![path.clone()]);

            let a = ct1.tensor_shared("w", &dev).unwrap();
            let b = ct2.tensor_shared("w", &dev).unwrap();
            assert!(a.shares_storage(&b));
            assert_eq!(hanzo_ml::resident::quantized().len(), before + 1);
            drop((a, b, ct1, ct2));
            assert_eq!(hanzo_ml::resident::quantized().len(), before);
        }

        assert_eq!(hanzo_ml::resident::quantized().prune(), before);
    }

    #[cfg(unix)]
    #[test]
    fn concurrent_single_flight_loads_share_single_storage() {
        let _guard = REGISTRY_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = TestDir::new("single-flight");
        let dev = Device::Cpu;
        let t = hanzo_ml::Tensor::arange(0f32, 64., &dev)
            .unwrap()
            .reshape((2, 32))
            .unwrap();
        let qt = QTensor::quantize(&t, GgmlDType::Q8_0).unwrap();
        let path = dir.path().join("shared.gguf");
        write_gguf_file(&path, &[("w", &qt)]);

        let before = hanzo_ml::resident::quantized().len();
        let n_threads = 8usize;
        let barrier = std::sync::Arc::new(std::sync::Barrier::new(n_threads));

        let loaded: Vec<std::sync::Arc<QTensor>> = std::thread::scope(|sc| {
            let handles: Vec<_> = (0..n_threads)
                .map(|_| {
                    let path = path.clone();
                    let barrier = std::sync::Arc::clone(&barrier);
                    sc.spawn(move || {
                        let (mut f, mm) = open_mmap(&path);
                        let mut r = [&mut f];
                        let mut ct = Content::from_readers_with_mmaps(&mut r, vec![mm]).unwrap();
                        ct.set_stream_paths(vec![path]);
                        barrier.wait();
                        ct.tensor_shared("w", &Device::Cpu).unwrap()
                    })
                })
                .collect();
            handles.into_iter().map(|h| h.join().unwrap()).collect()
        });

        for other in &loaded[1..] {
            assert!(loaded[0].shares_storage(other));
        }
        assert_eq!(hanzo_ml::resident::quantized().len(), before + 1);
        drop(loaded);
        assert_eq!(hanzo_ml::resident::quantized().prune(), before);
    }

    #[test]
    fn single_flight_failed_load_recovers_without_poisoning() {
        use std::sync::atomic::{AtomicUsize, Ordering};
        use std::sync::{Arc, Barrier};

        let reg = Arc::new(hanzo_ml::resident::Registry::<hanzo_ml::Tensor>::default());
        let dev = Device::Cpu;
        let id = hanzo_ml::resident::content(b"gguf-single-flight-fail-recover");
        let meta = hanzo_ml::resident::Meta::new(GgmlDType::Q8_0, &[2, 32], &dev);
        let attempts = Arc::new(AtomicUsize::new(0));
        let barrier = Arc::new(Barrier::new(2));

        let (r1, r2) = std::thread::scope(|sc| {
            let spawn = || {
                let reg = Arc::clone(&reg);
                let id = id.clone();
                let meta = meta.clone();
                let attempts = Arc::clone(&attempts);
                let barrier = Arc::clone(&barrier);
                sc.spawn(move || {
                    barrier.wait();
                    reg.share(
                        Some(id),
                        meta,
                        || Ok(None),
                        || {
                            let n = attempts.fetch_add(1, Ordering::SeqCst);
                            std::thread::sleep(std::time::Duration::from_millis(20));
                            if n == 0 {
                                Err(hanzo_ml::Error::Msg("simulated load failure".into()))
                            } else {
                                hanzo_ml::Tensor::ones((2, 32), hanzo_ml::DType::F32, &Device::Cpu)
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
        let live = r1.or(r2).unwrap();

        let reused = reg
            .share(
                Some(id),
                meta,
                || Ok(None),
                || Err(hanzo_ml::Error::Msg("must reuse recovered entry".into())),
            )
            .unwrap();
        assert_eq!(live.id(), reused.id());
        assert_eq!(reg.len(), 1);

        drop((live, reused));
        assert_eq!(reg.prune(), 0);
    }

    #[test]
    fn checkpoint_replacement_invalidates_sidecar_and_cache() {
        let _guard = REGISTRY_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = TestDir::new("replace");
        let dev = Device::Cpu;
        let path = dir.path().join("ckpt.gguf");

        let v1 = hanzo_ml::Tensor::ones((2, 32), hanzo_ml::DType::F32, &dev).unwrap();
        let q_v1 = QTensor::quantize(&v1, GgmlDType::Q8_0).unwrap();
        write_gguf_file(&path, &[("w", &q_v1)]);

        let mut sc1 = hanzo_ml::quantized::Sidecar::open(&path).unwrap();
        let (ct_raw1, mm_raw1) = gguf_file::Content::read_mmap(&path).unwrap();
        let d1 = ct_raw1.tensor_infos["w"]
            .digest(&mm_raw1, ct_raw1.tensor_data_offset)
            .unwrap();
        sc1.put("w", d1);
        sc1.save().unwrap();
        assert_eq!(
            hanzo_ml::quantized::Sidecar::open(&path).unwrap().get("w"),
            Some(d1)
        );

        let (mut f1, mm1) = open_mmap(&path);
        let mut r1 = [&mut f1];
        let mut ct1 = Content::from_readers_with_mmaps(&mut r1, vec![mm1]).unwrap();
        ct1.set_stream_paths(vec![path.clone()]);
        let cpu1 = ct1.tensor_shared("w", &dev).unwrap();

        let v2 = (&v1 * 5.0).unwrap();
        let q_v2 = QTensor::quantize(&v2, GgmlDType::Q8_0).unwrap();
        write_gguf_file(&path, &[("w", &q_v2), ("extra", &q_v2)]);

        let mut sc2 = hanzo_ml::quantized::Sidecar::open(&path).unwrap();
        assert!(
            sc2.get("w").is_none(),
            "sidecar must invalidate cached digest when checkpoint file changes"
        );
        let (ct_raw2, mm_raw2) = gguf_file::Content::read_mmap(&path).unwrap();
        let d2 = ct_raw2.tensor_infos["w"]
            .digest(&mm_raw2, ct_raw2.tensor_data_offset)
            .unwrap();
        assert_ne!(d1, d2);
        sc2.put("w", d2);
        sc2.save().unwrap();

        let (mut f2, mm2) = open_mmap(&path);
        let mut r2 = [&mut f2];
        let mut ct2 = Content::from_readers_with_mmaps(&mut r2, vec![mm2]).unwrap();
        ct2.set_stream_paths(vec![path.clone()]);
        let cpu2 = ct2.tensor_shared("w", &dev).unwrap();
        assert!(!cpu1.shares_storage(&cpu2));
        let vals_cpu2 = cpu2
            .dequantize(&dev)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert!(
            (vals_cpu2[0] - 5.0).abs() < 0.2,
            "expected ~5.0, got {}",
            vals_cpu2[0]
        );
    }

    #[test]
    fn cpu_staging_does_not_pollute_resident_cache() {
        let _guard = REGISTRY_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let dir = TestDir::new("cpu-staging");
        let dev = Device::Cpu;
        let t = hanzo_ml::Tensor::arange(0f32, 64., &dev)
            .unwrap()
            .reshape((2, 32))
            .unwrap();
        let qt = QTensor::quantize(&t, GgmlDType::Q8_0).unwrap();
        let path = dir.path().join("stage.gguf");
        write_gguf_file(&path, &[("w", &qt)]);

        let before = hanzo_ml::resident::quantized().len();
        {
            let (mut f, mm) = open_mmap(&path);
            let mut readers = [&mut f];
            let mut ct = Content::from_readers_with_mmaps(&mut readers, vec![mm]).unwrap();
            ct.set_stream_paths(vec![path.clone()]);

            let _staged = ct.tensor("w", &dev).unwrap();
            assert_eq!(
                hanzo_ml::resident::quantized().len(),
                before,
                "CPU staging via Content::tensor must not populate the resident cache"
            );
        }

        let mut sidecar_path = path.as_os_str().to_owned();
        sidecar_path.push(".blake3.json");
        assert!(
            !std::path::Path::new(&sidecar_path).exists(),
            "CPU-only load must stay lazy and unhashed (no sidecar written)"
        );
        assert_eq!(hanzo_ml::resident::quantized().len(), before);
    }
}

impl<R: std::io::Seek + std::io::Read> Drop for Content<'_, R> {
    fn drop(&mut self) {
        for (_, sidecar) in self.shards.iter_mut() {
            if let Some(sc) = sidecar {
                if let Err(e) = sc.save() {
                    tracing::warn!("could not write tensor digest sidecar: {e}");
                }
            }
        }
    }
}

/// Release OS page-cache pages for a GGUF weight slice immediately after uploading it to a GPU
/// buffer: prevents 11.5-13 GiB models from double-buffering in Linux/macOS
/// page cache alongside VRAM/GTT on 16-24 GB UMA consoles and handhelds.
#[cfg(unix)]
fn advise_uploaded_tensor_dontneed(
    mmap: &memmap2::Mmap,
    tensor_data_offset: u64,
    info: &hanzo_ml::quantized::gguf_file::TensorInfo,
) {
    let start = (tensor_data_offset + info.offset) as usize;
    let bytes =
        (info.shape.elem_count() / info.ggml_dtype.block_size()) * info.ggml_dtype.type_size();
    let end = start.saturating_add(bytes).min(mmap.len());
    if end <= start {
        return;
    }
    let page = unsafe {
        let ps = libc::sysconf(libc::_SC_PAGESIZE);
        if ps > 0 { ps as usize } else { 4096 }
    };
    // Only drop interior full pages so adjacent tensors sharing a boundary page are undisturbed.
    let lo = start.div_ceil(page).saturating_mul(page);
    let hi = (end / page).saturating_mul(page);
    if hi > lo {
        unsafe {
            let _ = libc::madvise(
                mmap.as_ptr().add(lo) as *mut libc::c_void,
                hi - lo,
                libc::MADV_DONTNEED,
            );
        }
    }
}

#[cfg(not(unix))]
fn advise_uploaded_tensor_dontneed(
    _mmap: &memmap2::Mmap,
    _tensor_data_offset: u64,
    _info: &hanzo_ml::quantized::gguf_file::TensorInfo,
) {}
