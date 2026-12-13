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
    // When non-empty (paired one-per-shard with `contents`) and streaming is enabled, stacked MoE
    // expert banks (rank-3 tensors) are kept on disk and preaded per-expert through the LRU cache
    // instead of loaded resident -- the low-memory mode for huge MoEs (e.g. GLM-5.2).
    stream_paths: Vec<std::path::PathBuf>,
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

        // A file may spell its architecture upstream's way (`GGUFArchitecture::Zen6` reads
        // `qwen4exp`). Its metadata is read under our name, so every key lookup sees one spelling.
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
            stream_paths: Vec::new(),
            arch,
            all_metadata,
        })
    }

    /// Enable mmap-backed tensor reads. `mmaps` must be paired one-per-shard with the readers.
    pub fn set_mmaps(&mut self, mmaps: Vec<std::sync::Arc<memmap2::Mmap>>) {
        debug_assert_eq!(mmaps.len(), self.contents.len());
        self.mmaps = mmaps;
    }

    /// Enable disk-streaming of stacked expert banks. `paths` must be paired one-per-shard with the
    /// readers; a rank-3 tensor is then opened as a `QStorage::Stream` over its shard file.
    pub fn set_stream_paths(&mut self, paths: Vec<std::path::PathBuf>) {
        debug_assert_eq!(paths.len(), self.contents.len());
        self.stream_paths = paths;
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
                if let Some(path) = self.stream_paths.get(i).cloned() {
                    return self.contents[i].tensor_stream(&path, name);
                }
            }
            let mmap = self.mmaps.get(i).cloned();
            let tensor_info = self.contents[i].tensor_infos.get(name).unwrap();
            return match mmap {
                Some(mmap) => tensor_info.read_mmap(&mmap, offset, device),
                None => tensor_info.read(&mut *self.readers[i], offset, device),
            };
        }
        hanzo_ml::bail!("Cannot find tensor info for {name}")
    }

    /// Load a tensor by name, sharing an `Arc<QTensor>` across multiple models loaded in the same
    /// process whenever the underlying GGUF shard file `(dev, ino)` (or canonical path), absolute
    /// byte offset, shape, dtype, and target device match (e.g. the 20 GiB `per_layer_token_embd`
    /// PLE n-gram table shared by `zen7`, `zen7-mini`, `zen7-coder`, and `zen7-cyber`).
    pub fn tensor_shared(
        &mut self,
        name: &str,
        device: &Device,
    ) -> Result<std::sync::Arc<QTensor>> {
        use std::sync::{Arc, Mutex, OnceLock, Weak};

        #[derive(Hash, PartialEq, Eq)]
        struct SharedGgufKey {
            file_id: (u64, u64),
            fallback_path: Option<std::path::PathBuf>,
            abs_offset: u64,
            dtype: u32,
            dims: Vec<usize>,
            device_key: String,
        }

        static CACHE: OnceLock<Mutex<HashMap<SharedGgufKey, Weak<QTensor>>>> = OnceLock::new();

        let key = self.contents.iter().enumerate().find_map(|(i, c)| {
            let info = c.tensor_infos.get(name)?;
            let path = self.stream_paths.get(i)?;
            let meta = std::fs::metadata(path).ok()?;
            #[cfg(unix)]
            let (file_id, fallback_path) = {
                use std::os::unix::fs::MetadataExt;
                ((meta.dev(), meta.ino()), None)
            };
            #[cfg(not(unix))]
            let (file_id, fallback_path) = (
                (0u64, meta.len()),
                Some(std::fs::canonicalize(path).unwrap_or_else(|_| path.clone())),
            );
            Some(SharedGgufKey {
                file_id,
                fallback_path,
                abs_offset: c.tensor_data_offset.saturating_add(info.offset),
                dtype: info.ggml_dtype as u32,
                dims: info.shape.dims().to_vec(),
                device_key: format!("{:?}", device.location()),
            })
        });

        if let Some(key) = key {
            let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
            {
                let mut guard = cache.lock().expect("shared GGUF tensor cache poisoned");
                if let Some(existing) = guard.get(&key).and_then(Weak::upgrade) {
                    info!(
                        tensor = name,
                        device = ?device.location(),
                        "GGUF shared tensor dedup hit: reusing already-loaded tensor across models"
                    );
                    return Ok(existing);
                }
                guard.retain(|_, v| v.strong_count() > 0);
            }
            let loaded = Arc::new(self.tensor(name, device)?);
            let mut guard = cache.lock().expect("shared GGUF tensor cache poisoned");
            if let Some(existing) = guard.get(&key).and_then(Weak::upgrade) {
                return Ok(existing);
            }
            guard.insert(key, Arc::downgrade(&loaded));
            return Ok(loaded);
        }

        Ok(Arc::new(self.tensor(name, device)?))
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

    /// Upstream's spelling reads as zen6, its keys moved under zen6.
    #[test]
    fn upstream_spelling_reads_as_zen6() {
        let arch = Value::String("qwen4exp".to_string());
        let blocks = Value::U32(48);
        let kv = [
            ("general.architecture", &arch),
            ("qwen4exp.block_count", &blocks),
        ];
        let mut buf = Cursor::new(Vec::new());
        gguf_file::write(&mut buf, &kv, &[]).unwrap();
        let mut cur = Cursor::new(buf.into_inner());
        let mut readers = [&mut cur];
        let ct = Content::from_readers(&mut readers).unwrap();
        assert!(matches!(ct.arch(), GGUFArchitecture::Zen6));
        assert_eq!(ct.arch().to_string(), "zen6");
        let md = ct.get_metadata();
        assert_eq!(md["general.architecture"].to_string().unwrap(), "zen6");
        assert_eq!(md["zen6.block_count"].to_u32().unwrap(), 48);
        assert_eq!(md.len(), 2);
    }

    /// Native Zen 7 / Qwen4MoE GGUF architecture spellings normalize cleanly to Zen6.
    #[test]
    fn zen7_and_qwen4moe_spellings_read_as_zen6() {
        for raw_arch in ["zen7", "qwen4moe"] {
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
            assert!(matches!(ct.arch(), GGUFArchitecture::Zen6));
            assert_eq!(ct.arch().to_string(), "zen6");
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
}
