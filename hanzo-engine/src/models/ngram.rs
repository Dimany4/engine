#![allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]

//! Hashed n-gram memory of zen6 (Qwen3.8-Flash-Next; GGUF `per_layer_token_embd` +
//! `blk.1.ple_*`).
//!
//! Each token's n-grams (orders 2..=ngram_size, `heads_per_ngram` hash heads each) pick rows of one
//! large table; the rows, concatenated, are the embedding `e`. The block gates a value projection of
//! `e` per residual stream, runs it through a causal depthwise conv dilated by the n-gram order, and
//! returns the delta the model adds to its streams.

use std::io::{Read, Seek};
use std::sync::Arc;

use hanzo_ml::quantized::QTensor;
use hanzo_ml::{bail, DType, Device, IndexOp, Result, Tensor, D};
use hanzo_quant::QuantMethod;

use crate::gguf::Content;
use crate::kv_cache::RecurrentLayerConfig;
use crate::models::gdn::{sigmoid, GdnLayerCache};
use crate::models::quantized_qwen3_5_moe::gguf_qmm;
use crate::utils::gguf_metadata::ContentMetadata;

/// The n-gram hash: token ids to table rows, computed on the host in u64.
pub(crate) struct Hash {
    /// Segment separator, `ple.eos_token_id`. Not the tokenizer's EOS.
    eos: u32,
    heads: usize,
    /// One multiplier per n-gram position, `mult[i]` for the token `i` places back.
    mult: Vec<u64>,
    /// Per head, orders 2..=ngram_size in turn: the head's first row and its (prime) row count.
    offset: Vec<u64>,
    size: Vec<u64>,
}

impl Hash {
    /// The constants the converter stored under `ple.*`; nothing is derived here.
    pub(crate) fn from_gguf(md: &ContentMetadata) -> Result<Self> {
        let int = |k: &str| md.get_value::<u32>(k).map_err(hanzo_ml::Error::msg);
        let ints = |k: &str| md.get_value::<Vec<u64>>(k).map_err(hanzo_ml::Error::msg);
        let order = int("ple.ngram_size")? as usize;
        let hash = Self {
            eos: int("ple.eos_token_id")?,
            heads: int("ple.heads_per_ngram")? as usize,
            mult: ints("ple.layer_multipliers")?,
            offset: ints("ple.head_offsets")?,
            size: ints("ple.head_vocab_sizes")?,
        };
        // The head tables sit end to end and every row fits a u32 id.
        let end = hash
            .offset
            .iter()
            .zip(&hash.size)
            .try_fold(0u64, |at, (&o, &s)| (o == at).then_some(at + s));
        if order < 2
            || hash.mult.len() != order
            || hash.size.len() != (order - 1) * hash.heads
            || hash.offset.len() != hash.size.len()
            || !end.is_some_and(|end| end <= u64::from(u32::MAX))
        {
            bail!(
                "n-gram hash metadata is inconsistent: order {order}, {} heads, {} multipliers, {} offsets, {} sizes",
                hash.heads,
                hash.mult.len(),
                hash.offset.len(),
                hash.size.len()
            );
        }
        Ok(hash)
    }

    /// The hash from a safetensors checkpoint's I64 buffers at `vb`
    /// (`...ple.ple_embedding`: `layer_multipliers`, `ngram_heads_vocab_sizes`,
    /// `ngram_heads_offsets`), with `eos` the config's `eos_token_id` and `heads` its
    /// `heads_per_ngram`.
    pub(crate) fn new(vb: &hanzo_quant::ShardedVarBuilder, eos: u32, heads: usize) -> Result<Self> {
        let host = vb.clone().set_device(Device::Cpu);
        let u64s = |name: &str| -> Result<Vec<u64>> {
            Ok(host
                .get_unchecked_dtype(name, DType::I64)?
                .to_vec1::<i64>()?
                .into_iter()
                .map(|v| v as u64)
                .collect())
        };
        Self::checked(
            Self {
                eos,
                heads,
                mult: u64s("layer_multipliers")?,
                offset: u64s("ngram_heads_offsets")?,
                size: u64s("ngram_heads_vocab_sizes")?,
            },
            None,
        )
    }

    /// Reconstruct the n-gram hash constants deterministically from `TextConfig` (as MLX
    /// pre-sanitized checkpoints omit the constant buffers).
    pub(crate) fn from_config(text: &crate::models::zen6::TextConfig) -> Result<Self> {
        const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
        const M1: u64 = 0xBF58_476D_1CE4_E5B9;
        const M2: u64 = 0x94D0_49BB_1331_11EB;
        let splitmix64 = |mut v: u64| -> u64 {
            v = v.wrapping_add(GAMMA);
            v = (v ^ (v >> 30)).wrapping_mul(M1);
            v = (v ^ (v >> 27)).wrapping_mul(M2);
            v ^ (v >> 31)
        };
        let half = (((1u64 << 63) - 1) / (text.vocab_size.max(1) as u64) / 2).max(1);
        let mult: Vec<u64> = (0..text.ngram_size)
            .map(|i| {
                let s = text.seed.wrapping_add(GAMMA.wrapping_mul((i + 1) as u64));
                2 * (splitmix64(s) % half) + 1
            })
            .collect();
        let size = text.ngram_head_sizes();
        let mut offset = Vec::with_capacity(size.len());
        let mut acc = 0u64;
        for &s in &size {
            offset.push(acc);
            acc += s;
        }
        Self::checked(
            Self {
                eos: text.eos_token_id,
                heads: text.heads_per_ngram,
                mult,
                offset,
                size,
            },
            Some(text.ngram_size),
        )
    }

    /// `hash` if its tables sit end to end, every row fits a u32 id and the counts agree.
    fn checked(hash: Self, order: Option<usize>) -> Result<Self> {
        let order = order.unwrap_or(hash.mult.len());
        let end = hash
            .offset
            .iter()
            .zip(&hash.size)
            .try_fold(0u64, |at, (&o, &s)| (o == at).then_some(at + s));
        if order < 2
            || hash.mult.len() != order
            || hash.size.len() != (order - 1) * hash.heads
            || hash.offset.len() != hash.size.len()
            || !end.is_some_and(|end| end <= u64::from(u32::MAX))
        {
            bail!(
                "n-gram hash is inconsistent: order {order}, {} heads, {} multipliers, {} offsets, {} sizes",
                hash.heads,
                hash.mult.len(),
                hash.offset.len(),
                hash.size.len()
            );
        }
        Ok(hash)
    }

    /// The n-gram order, `ple.ngram_size`.
    fn order(&self) -> usize {
        self.mult.len()
    }

    /// The table rows of each token of `chunk`, `(order - 1) · heads` per token, orders 2..=order
    /// in turn. `prior` is the sequence before the chunk; only its last `order - 1` tokens matter,
    /// and missing ones read as EOS.
    pub(crate) fn rows(&self, prior: &[u32], chunk: &[u32]) -> Vec<u32> {
        let span = self.order() - 1;
        let mut seq = vec![self.eos; span.saturating_sub(prior.len())];
        seq.extend_from_slice(&prior[prior.len().saturating_sub(span)..]);
        seq.extend_from_slice(chunk);
        let mut rows = Vec::with_capacity(chunk.len() * self.size.len());
        for t in span..seq.len() {
            // mixed_n = XOR over i < n of x[t-i]·mult[i]. An EOS at t-i cuts off every older
            // token, which then reads as EOS; the token at t is never cut. No product overflows:
            // each multiplier is below 2^63 / vocab.
            let mut mixed = u64::from(seq[t]) * self.mult[0];
            let mut cut = false;
            for n in 2..=self.order() {
                let back = seq[t + 1 - n];
                mixed ^= u64::from(if cut { self.eos } else { back }) * self.mult[n - 1];
                cut |= back == self.eos;
                // row = mixed_n mod size + offset, per head.
                for h in (n - 2) * self.heads..(n - 1) * self.heads {
                    rows.push((mixed % self.size[h] + self.offset[h]) as u32);
                }
            }
        }
        rows
    }
}

/// Canonical sorted file-identity key (`(dev, ino)` on Unix, `(0, len) + canonical_path` elsewhere).
fn canonical_ple_file_ids(
    weights: &[std::path::PathBuf],
) -> Vec<((u64, u64), Option<std::path::PathBuf>)> {
    let mut files: Vec<((u64, u64), Option<std::path::PathBuf>)> = weights
        .iter()
        .filter_map(|p| {
            let meta = std::fs::metadata(p).ok()?;
            #[cfg(unix)]
            {
                use std::os::unix::fs::MetadataExt;
                Some(((meta.dev(), meta.ino()), None))
            }
            #[cfg(not(unix))]
            {
                Some((
                    (0u64, meta.len()),
                    Some(std::fs::canonicalize(p).unwrap_or_else(|_| p.clone())),
                ))
            }
        })
        .collect();
    files.sort();
    files.dedup();
    files
}

/// Advise the OS kernel for pure demand-paged random access (`MADV_RANDOM`) on a host-mapped PLE
/// byte range so the multi-GB table never triggers sequential OS read-ahead stalls or eager faults.
#[cfg(unix)]
fn advise_ple_mmap_resident(map: &memmap2::Mmap, first: usize, end: usize, label: &str) {
    let hi = end.min(map.len());
    if hi <= first {
        return;
    }
    let page = unsafe {
        let ps = libc::sysconf(libc::_SC_PAGESIZE);
        if ps > 0 {
            ps as usize
        } else {
            4096
        }
    };
    let lo = (first / page) * page;
    let len = hi.saturating_sub(lo);
    if len == 0 {
        return;
    }
    let ptr = unsafe { map.as_ptr().add(lo) };
    unsafe {
        let rc = libc::madvise(ptr as *mut libc::c_void, len, libc::MADV_RANDOM);
        if rc != 0 {
            tracing::debug!(
                label,
                bytes_mib = len / (1024 * 1024),
                err = %std::io::Error::last_os_error(),
                "PLE mmap MADV_RANDOM advisory returned non-zero (continuing)"
            );
        }
    }
}

#[cfg(not(unix))]
fn advise_ple_mmap_resident(_map: &memmap2::Mmap, _first: usize, _end: usize, _label: &str) {}

/// Sort and coalesce page-aligned `(offset, len)` spans for the PLE `rows` touched in one step.
/// Issuing one batched `madvise(MADV_WILLNEED)` across merged spans gives NVMe a deep parallel
/// I/O queue instead of 16 serial page faults per token, while `MADV_DONTNEED`
/// under `--no-page-cache` keeps resident PLE page cache near 0 MiB.
fn merge_ple_page_ranges(
    base: usize,
    row_bytes: usize,
    rows: &[u32],
    page_size: usize,
    map_len: usize,
) -> Vec<(usize, usize)> {
    if rows.is_empty() || row_bytes == 0 || page_size == 0 {
        return Vec::new();
    }
    let mut ranges: Vec<(usize, usize)> = Vec::with_capacity(rows.len());
    for &r in rows {
        let Some(start) = (r as usize).checked_mul(row_bytes).and_then(|o| base.checked_add(o))
        else {
            continue;
        };
        let end = start.saturating_add(row_bytes).min(map_len);
        if end <= start {
            continue;
        }
        let lo = (start / page_size) * page_size;
        let hi = end.div_ceil(page_size).saturating_mul(page_size).min(map_len);
        if hi > lo {
            ranges.push((lo, hi));
        }
    }
    if ranges.is_empty() {
        return ranges;
    }
    ranges.sort_unstable_by_key(|&(lo, _)| lo);
    let mut merged: Vec<(usize, usize)> = Vec::with_capacity(ranges.len());
    for (lo, hi) in ranges {
        if let Some(last) = merged.last_mut() {
            if lo <= last.1 {
                last.1 = last.1.max(hi);
                continue;
            }
        }
        merged.push((lo, hi));
    }
    merged
}

#[cfg(unix)]
fn advise_ple_rows_batch(
    map: &memmap2::Mmap,
    base: usize,
    row_bytes: usize,
    rows: &[u32],
    advice: libc::c_int,
) {
    let page = unsafe {
        let ps = libc::sysconf(libc::_SC_PAGESIZE);
        if ps > 0 { ps as usize } else { 4096 }
    };
    for (lo, hi) in merge_ple_page_ranges(base, row_bytes, rows, page, map.len()) {
        let len = hi - lo;
        if len > 0 {
            unsafe {
                let _ = libc::madvise(map.as_ptr().add(lo) as *mut libc::c_void, len, advice);
            }
        }
    }
}

#[cfg(not(unix))]
fn advise_ple_rows_batch(
    _map: &memmap2::Mmap,
    _base: usize,
    _row_bytes: usize,
    _rows: &[u32],
    _advice: i32,
) {}

/// The FP8 n-gram table of a safetensors checkpoint, read from its file mapping(s) row by row.
///
/// The checkpoint splits the table into `shard_{i}` tensors of `rows_per_shard` rows that may
/// reside in one safetensors file or span multiple shard files (`ple-000..004.safetensors`,
/// `model-00001..00005-of-00011.safetensors`); `ngram_embedding.weight_scale` may be `BF16` or
/// `F32` and may live in any checkpoint file. Row `r` is `width` bytes in shard `r /
/// rows_per_shard` at offset `(r % rows_per_shard) · width`.
pub(crate) struct Fp8Table {
    /// Per-shard `(mmap, absolute byte offset)` indexed by shard id `0..num_shards`.
    shards: Vec<(Arc<memmap2::Mmap>, usize)>,
    rows_per_shard: usize,
    width: usize,
    /// `ngram_embedding.weight_scale` (BF16 or F32), as f32.
    scale: f32,
}

impl Fp8Table {
    /// The table under `prefix` (`...ngram_embedding`) across `weights`: headers parsed across all
    /// shard files, every file holding table shards mapped once and advised random access, and
    /// `weight_scale` read as BF16 or F32 from whichever shard holds it.
    pub(crate) fn open(weights: &[std::path::PathBuf], prefix: &str) -> Result<Self> {
        use std::collections::{BTreeMap, HashMap};
        use std::io::Read;

        let shard_prefix = format!("{prefix}.shard_");
        let scale_name = format!("{prefix}.weight_scale");

        // shard_idx -> (file_idx, dtype, shape, start, stop)
        let mut found_shards: BTreeMap<usize, (usize, String, Vec<usize>, usize, usize)> =
            BTreeMap::new();
        // Optional indexed owner filename for `scale_name` from sibling `model.safetensors.index.json`.
        let indexed_scale_owner: Option<String> = weights
            .first()
            .and_then(|p| p.parent())
            .filter(|dir| weights.iter().all(|w| w.parent() == Some(*dir)))
            .and_then(|dir| {
                hanzo_quant::pinned::read(&dir.join("model.safetensors.index.json")).ok()
            })
            .and_then(|bytes| serde_json::from_slice::<serde_json::Value>(&bytes).ok())
            .and_then(|v| {
                v.get("weight_map")?
                    .get(&scale_name)?
                    .as_str()
                    .map(str::to_owned)
            });
        // Collect every occurrence of `weight_scale` so duplicate copies across shards
        // (e.g. shard 1 + shard 6) are resolved deterministically against `model.safetensors.index.json`
        // instead of silently overwriting.
        let mut found_scales: Vec<(usize, String, usize, usize)> = Vec::new();

        for (file_idx, path) in weights.iter().enumerate() {
            let mut f = std::fs::File::open(path).map_err(hanzo_ml::Error::wrap)?;
            let mut len = [0u8; 8];
            f.read_exact(&mut len).map_err(hanzo_ml::Error::wrap)?;
            let n = u64::from_le_bytes(len) as usize;
            let mut buf = vec![0u8; n];
            f.read_exact(&mut buf).map_err(hanzo_ml::Error::wrap)?;
            let header: HashMap<String, serde_json::Value> =
                serde_json::from_slice(&buf).map_err(hanzo_ml::Error::wrap)?;
            let parse_meta = |v: &serde_json::Value| -> Option<(String, Vec<usize>, usize, usize)> {
                let off = v["data_offsets"].as_array()?;
                Some((
                    v["dtype"].as_str()?.to_string(),
                    v["shape"]
                        .as_array()?
                        .iter()
                        .map(|d| d.as_u64().unwrap_or(0) as usize)
                        .collect(),
                    8 + n + off[0].as_u64()? as usize,
                    8 + n + off[1].as_u64()? as usize,
                ))
            };
            if let Some(v) = header.get(&scale_name) {
                if let Some((sdtype, _, sstart, sstop)) = parse_meta(v) {
                    found_scales.push((file_idx, sdtype, sstart, sstop));
                }
            }
            for (name, v) in &header {
                let Some(rest) = name.strip_prefix(&shard_prefix) else {
                    continue;
                };
                let Some(idx_str) = rest.strip_suffix(".weight") else {
                    continue;
                };
                let Ok(shard_idx) = idx_str.parse::<usize>() else {
                    continue;
                };
                let Some((dtype, shape, start, stop)) = parse_meta(v) else {
                    continue;
                };
                found_shards.insert(shard_idx, (file_idx, dtype, shape, start, stop));
            }
        }

        let Some((_, dtype0, shape0, _, _)) = found_shards.get(&0) else {
            bail!("no weight file holds {prefix}.shard_0.weight");
        };
        if dtype0 != "F8_E4M3" || shape0.len() != 2 {
            bail!("{prefix}.shard_0 is {dtype0} {shape0:?}, expected 2-D F8_E4M3");
        }
        let (rows_per_shard, width) = (shape0[0], shape0[1]);

        let chosen_scale = if found_scales.len() > 1 {
            let owner_match = indexed_scale_owner.as_deref().and_then(|owner| {
                found_scales.iter().find(|(idx, _, _, _)| {
                    weights[*idx].file_name().and_then(|n| n.to_str()) == Some(owner)
                })
            });
            let selected = owner_match.unwrap_or(&found_scales[0]).clone();
            tracing::warn!(
                tensor = %scale_name,
                occurrences = found_scales.len(),
                selected_shard = %weights[selected.0].display(),
                "duplicate ngram_embedding.weight_scale found across shards; using canonical owner"
            );
            Some(selected)
        } else {
            found_scales.into_iter().next()
        };
        let Some((scale_file_idx, sdtype, sstart, sstop)) = chosen_scale else {
            bail!("{prefix}.weight_scale is missing from checkpoint weight files");
        };

        // Map each file that holds at least one shard (or the weight_scale), tracking shard byte
        // ranges per file so we can advise MADV_RANDOM once per file.
        let mut maps: HashMap<usize, Arc<memmap2::Mmap>> = HashMap::new();
        let mut file_ranges: HashMap<usize, (usize, usize)> = HashMap::new();
        let mut shards = Vec::with_capacity(found_shards.len());
        for expected_idx in 0..found_shards.len() {
            let Some((file_idx, dtype, shape, start, stop)) = found_shards.get(&expected_idx)
            else {
                bail!("{prefix}.shard_{expected_idx}.weight is missing (non-contiguous shards)");
            };
            if dtype != "F8_E4M3" || shape.as_slice() != [rows_per_shard, width] {
                bail!("{prefix}.shard_{expected_idx} is {dtype} {shape:?}");
            }
            let map = match maps.get(file_idx) {
                Some(m) => m.clone(),
                None => {
                    let f =
                        std::fs::File::open(&weights[*file_idx]).map_err(hanzo_ml::Error::wrap)?;
                    let m =
                        Arc::new(unsafe { memmap2::Mmap::map(&f).map_err(hanzo_ml::Error::wrap)? });
                    maps.insert(*file_idx, m.clone());
                    m
                }
            };
            file_ranges
                .entry(*file_idx)
                .and_modify(|(lo, hi)| {
                    *lo = (*lo).min(*start);
                    *hi = (*hi).max(*stop);
                })
                .or_insert((*start, *stop));
            shards.push((map, *start));
        }

        for (file_idx, (first, end)) in &file_ranges {
            let map = &maps[file_idx];
            advise_ple_mmap_resident(map, *first, *end, prefix);
        }

        let scale_map = match maps.get(&scale_file_idx) {
            Some(m) => m.clone(),
            None => {
                let f =
                    std::fs::File::open(&weights[scale_file_idx]).map_err(hanzo_ml::Error::wrap)?;
                Arc::new(unsafe { memmap2::Mmap::map(&f).map_err(hanzo_ml::Error::wrap)? })
            }
        };
        let scale = match sdtype.as_str() {
            "BF16" => {
                if sstop < sstart + 2 || sstart + 2 > scale_map.len() {
                    bail!("{prefix}.weight_scale BF16 data truncated");
                }
                half::bf16::from_le_bytes([scale_map[sstart], scale_map[sstart + 1]]).to_f32()
            }
            "F32" => {
                if sstop < sstart + 4 || sstart + 4 > scale_map.len() {
                    bail!("{prefix}.weight_scale F32 data truncated");
                }
                f32::from_le_bytes([
                    scale_map[sstart],
                    scale_map[sstart + 1],
                    scale_map[sstart + 2],
                    scale_map[sstart + 3],
                ])
            }
            d => bail!("{prefix}.weight_scale is {d}, expected BF16 or F32"),
        };

        Ok(Self {
            shards,
            rows_per_shard,
            width,
            scale,
        })
    }

    /// Fast content fingerprint of this FP8 table (geometry + scale + head/middle/tail 64 bytes
    /// of every shard via SHA-256), enabling zero-duplication sharing across both hardlinked AND
    /// differently-sharded checkpoints (e.g. 1-file merged `zen7` vs 5-file split `zen7-mini`).
    fn content_fingerprint(&self) -> [u8; 32] {
        use sha2::{Digest, Sha256};
        let mut h = Sha256::new();
        h.update((self.shards.len() as u64).to_le_bytes());
        h.update((self.rows_per_shard as u64).to_le_bytes());
        h.update((self.width as u64).to_le_bytes());
        h.update(self.scale.to_bits().to_le_bytes());
        let shard_bytes = self.rows_per_shard.saturating_mul(self.width);
        let sample = shard_bytes.min(64);
        for (map, base) in &self.shards {
            let end = base.saturating_add(shard_bytes).min(map.len());
            if *base < end {
                let slice = &map[*base..end];
                h.update(&slice[..sample.min(slice.len())]);
                let mid = slice.len() / 2;
                let mid_end = (mid + sample).min(slice.len());
                h.update(&slice[mid..mid_end]);
                let tail_start = slice.len().saturating_sub(sample);
                h.update(&slice[tail_start..]);
            }
        }
        h.finalize().into()
    }

    /// Total mapped byte footprint of all FP8 PLE shards.
    pub(crate) fn total_bytes(&self) -> usize {
        self.shards
            .len()
            .saturating_mul(self.rows_per_shard)
            .saturating_mul(self.width)
    }

    /// Open or reuse an already-mapped `Fp8Table` in the same process whenever the table content
    /// matches (handles both hardlinked shards and differently-sharded layouts like 1-file `zen7`
    /// + 5-file `zen7-coder`/`zen7-cyber`/`zen7-mini`). Backed by the canonical single-flight
    /// `Weak<Fp8Table>` registry so concurrent opens do not duplicate mmaps and unloads free
    /// automatically.
    pub(crate) fn open_shared(weights: &[std::path::PathBuf], prefix: &str) -> Result<Arc<Self>> {
        use crate::resident_registry::{fp8_ple_open_flight, fp8_ple_tables, PleFileSetKey};

        let path_key = PleFileSetKey {
            prefix: prefix.to_string(),
            files: canonical_ple_file_ids(weights),
        };
        let (table, path_hit) = fp8_ple_open_flight().get_or_try_init_arc(path_key, || {
            let opened = Self::open(weights, prefix)?;
            let fp = opened.content_fingerprint();
            let (arc, content_hit) = fp8_ple_tables().get_or_insert_loaded(fp, opened);
            if content_hit {
                let saved = arc.total_bytes();
                tracing::info!(
                    prefix,
                    shards = arc.shards.len(),
                    saved_mib = saved / (1024 * 1024),
                    "PLE FP8 n-gram table dedup hit: sharing single host mmap across models"
                );
            }
            Ok(arc)
        })?;
        if path_hit {
            let saved = table.total_bytes();
            tracing::info!(
                prefix,
                shards = table.shards.len(),
                saved_mib = saved / (1024 * 1024),
                "PLE FP8 n-gram table single-flight hit: sharing single host mmap across models"
            );
        }
        Ok(table)
    }

    /// The raw E4M3 bytes of `rows`, `width` each.
    /// Parallelizes across CPU cores for prefill batches (`rows.len() >= 1024`, e.g. 65,536 rows
    /// for a 4,096-token Zen 7 chunk) while keeping single-token decode zero-overhead.
    pub(crate) fn bytes(&self, rows: &[u32]) -> Result<Vec<u8>> {
        let width = self.width;
        if rows.len() >= 1024 && width > 0 {
            use rayon::prelude::*;
            let rows_per_shard = self.rows_per_shard;
            let shards = &self.shards;
            let num_shards = shards.len();
            if let Some(&bad) = rows
                .iter()
                .find(|&&r| (r as usize) / rows_per_shard >= num_shards)
            {
                bail!("n-gram row {bad} is past the table");
            }
            let mut out = vec![0u8; rows.len() * width];
            out.par_chunks_exact_mut(width)
                .zip(rows.par_iter())
                .for_each(|(dst, &r)| {
                    let r = r as usize;
                    let (map, base) = &shards[r / rows_per_shard];
                    let at = base + (r % rows_per_shard) * width;
                    dst.copy_from_slice(&map[at..at + width]);
                });
            return Ok(out);
        }
        let mut out = Vec::with_capacity(rows.len() * width);
        for &r in rows {
            let r = r as usize;
            let shard = r / self.rows_per_shard;
            let Some((map, base)) = self.shards.get(shard) else {
                bail!("n-gram row {r} is past the table");
            };
            let at = base + (r % self.rows_per_shard) * width;
            out.extend_from_slice(&map[at..at + width]);
        }
        Ok(out)
    }
}

/// Per-head AFQ-quantized n-gram tables (`ngram_embedding.{0..H-1}.{weight,scales,biases}`)
/// memory-mapped on the host so only the queried rows are copied and dequantized per step.
struct AfqHeadShard {
    w_map: Arc<memmap2::Mmap>,
    w_start: usize,
    s_map: Arc<memmap2::Mmap>,
    s_start: usize,
    b_map: Arc<memmap2::Mmap>,
    b_start: usize,
    rows: usize,
}

pub(crate) struct AfqTable {
    heads: Vec<AfqHeadShard>,
    /// Packed `u32` words per row (`head_dim * bits / 32`).
    w_cols: usize,
    /// Scale/bias elements per row (`head_dim / group_size`).
    s_cols: usize,
    scale_dtype: DType,
    bits: hanzo_quant::AfqBits,
    group_size: hanzo_quant::AfqGroupSize,
}

impl AfqTable {
    pub(crate) fn open(
        weights: &[std::path::PathBuf],
        prefix: &str,
        num_heads: usize,
        bits: usize,
        group_size: usize,
    ) -> Result<Self> {
        use std::collections::HashMap;
        use std::io::Read;

        struct TensorLoc {
            map: Arc<memmap2::Mmap>,
            dtype: String,
            shape: Vec<usize>,
            start: usize,
            stop: usize,
        }

        let mut locs: HashMap<String, TensorLoc> = HashMap::new();
        let wanted_prefix = format!("{prefix}.");
        for path in weights {
            let mut f = std::fs::File::open(path).map_err(hanzo_ml::Error::wrap)?;
            let mut len = [0u8; 8];
            f.read_exact(&mut len).map_err(hanzo_ml::Error::wrap)?;
            let n = u64::from_le_bytes(len) as usize;
            let mut buf = vec![0u8; n];
            f.read_exact(&mut buf).map_err(hanzo_ml::Error::wrap)?;
            let header: HashMap<String, serde_json::Value> =
                serde_json::from_slice(&buf).map_err(hanzo_ml::Error::wrap)?;
            let matches: Vec<(String, String, Vec<usize>, usize, usize)> = header
                .into_iter()
                .filter_map(|(name, v)| {
                    if !name.starts_with(&wanted_prefix) {
                        return None;
                    }
                    let off = v.get("data_offsets")?.as_array()?;
                    let dtype = v.get("dtype")?.as_str()?.to_string();
                    let shape = v
                        .get("shape")?
                        .as_array()?
                        .iter()
                        .map(|d| d.as_u64().unwrap_or(0) as usize)
                        .collect();
                    Some((
                        name,
                        dtype,
                        shape,
                        8 + n + off[0].as_u64()? as usize,
                        8 + n + off[1].as_u64()? as usize,
                    ))
                })
                .collect();
            if matches.is_empty() {
                continue;
            }
            let map = Arc::new(unsafe { memmap2::Mmap::map(&f).map_err(hanzo_ml::Error::wrap)? });
            for (name, dtype, shape, start, stop) in matches {
                advise_ple_mmap_resident(&map, start, stop, &name);
                locs.insert(
                    name,
                    TensorLoc {
                        map: Arc::clone(&map),
                        dtype,
                        shape,
                        start,
                        stop,
                    },
                );
            }
        }

        let mut heads = Vec::with_capacity(num_heads);
        let mut w_cols = 0usize;
        let mut s_cols = 0usize;
        let mut scale_dtype = DType::BF16;

        for h in 0..num_heads {
            let wk = format!("{prefix}.{h}.weight");
            let sk = format!("{prefix}.{h}.scales");
            let bk = format!("{prefix}.{h}.biases");
            let w = locs
                .get(&wk)
                .ok_or_else(|| hanzo_ml::Error::Msg(format!("missing {wk}")))?;
            let s = locs
                .get(&sk)
                .ok_or_else(|| hanzo_ml::Error::Msg(format!("missing {sk}")))?;
            let b = locs
                .get(&bk)
                .ok_or_else(|| hanzo_ml::Error::Msg(format!("missing {bk}")))?;
            if w.dtype != "U32" || w.shape.len() != 2 {
                bail!("{wk} is {} {:?}, expected 2-D U32", w.dtype, w.shape);
            }
            if s.shape.len() != 2 || b.shape != s.shape || s.shape[0] != w.shape[0] {
                bail!("{sk}/{bk} shape mismatch with {wk}");
            }
            let sd = match s.dtype.as_str() {
                "BF16" => DType::BF16,
                "F16" => DType::F16,
                "F32" => DType::F32,
                other => bail!("{sk} unsupported scale dtype {other}"),
            };
            if h == 0 {
                w_cols = w.shape[1];
                s_cols = s.shape[1];
                scale_dtype = sd;
            } else if w.shape[1] != w_cols || s.shape[1] != s_cols || sd != scale_dtype {
                bail!("{wk} width/dtype mismatch across n-gram heads");
            }
            let _ = (w.stop, s.stop, b.stop);
            heads.push(AfqHeadShard {
                w_map: Arc::clone(&w.map),
                w_start: w.start,
                s_map: Arc::clone(&s.map),
                s_start: s.start,
                b_map: Arc::clone(&b.map),
                b_start: b.start,
                rows: w.shape[0],
            });
        }

        Ok(Self {
            heads,
            w_cols,
            s_cols,
            scale_dtype,
            bits: hanzo_quant::AfqBits::try_from(bits)?,
            group_size: hanzo_quant::AfqGroupSize::try_from(group_size)?,
        })
    }

    /// Open or reuse an already-mapped `AfqTable` in the same process when the shard files
    /// share identical `(dev, ino)` (enables zero-duplication PLE sharing for MLX/AFQ models on
    /// Apple Silicon Metal / Hanzo Desktop), backed by the canonical single-flight `Weak<AfqTable>`
    /// registry.
    pub(crate) fn open_shared(
        weights: &[std::path::PathBuf],
        prefix: &str,
        num_heads: usize,
        bits: usize,
        group_size: usize,
    ) -> Result<Arc<Self>> {
        use crate::resident_registry::{afq_ple_tables, AfqTableKey};

        let key = AfqTableKey {
            prefix: prefix.to_string(),
            num_heads,
            bits,
            group_size,
            files: canonical_ple_file_ids(weights),
        };
        let (opened, hit) = afq_ple_tables().get_or_try_init(key, || {
            Self::open(weights, prefix, num_heads, bits, group_size)
        })?;
        if hit {
            tracing::info!(
                prefix,
                heads = num_heads,
                "PLE AFQ n-gram table dedup hit: sharing single host mmap across models"
            );
        }
        Ok(opened)
    }

    fn gather_dequant(
        &self,
        global_rows: &[u32],
        offsets: &[u64],
        batch: usize,
        seq: usize,
        dev: &Device,
    ) -> Result<Tensor> {
        let num_heads = self.heads.len();
        let total_rows = global_rows.len();
        let w_row_bytes = self.w_cols * 4;
        let s_row_bytes = self.s_cols * self.scale_dtype.size_in_bytes();

        let mut w_bytes = Vec::with_capacity(total_rows * w_row_bytes);
        let mut s_bytes = Vec::with_capacity(total_rows * s_row_bytes);
        let mut b_bytes = Vec::with_capacity(total_rows * s_row_bytes);

        for (idx, &gr) in global_rows.iter().enumerate() {
            let h = idx % num_heads;
            let local = (u64::from(gr) - offsets[h]) as usize;
            let head = &self.heads[h];
            if local >= head.rows {
                bail!("n-gram head {h} row {local} >= {}", head.rows);
            }
            let wa = head.w_start + local * w_row_bytes;
            let sa = head.s_start + local * s_row_bytes;
            let ba = head.b_start + local * s_row_bytes;
            w_bytes.extend_from_slice(&head.w_map[wa..wa + w_row_bytes]);
            s_bytes.extend_from_slice(&head.s_map[sa..sa + s_row_bytes]);
            b_bytes.extend_from_slice(&head.b_map[ba..ba + s_row_bytes]);
        }

        let w_t = Tensor::from_raw_buffer(
            &w_bytes,
            DType::U32,
            &[total_rows, self.w_cols],
            &Device::Cpu,
        )?
        .to_device(dev)?;
        let s_t = Tensor::from_raw_buffer(
            &s_bytes,
            self.scale_dtype,
            &[total_rows, self.s_cols],
            &Device::Cpu,
        )?
        .to_device(dev)?;
        let b_t = Tensor::from_raw_buffer(
            &b_bytes,
            self.scale_dtype,
            &[total_rows, self.s_cols],
            &Device::Cpu,
        )?
        .to_device(dev)?;
        let deq = hanzo_quant::afq_dequantize_op(&w_t, &s_t, &b_t, self.group_size, self.bits)?;
        let head_dim = deq.dim(1)?;
        deq.reshape((batch, seq, num_heads * head_dim))?
            .to_dtype(DType::BF16)
    }
}

/// The table rows the hash picks from.
pub(crate) enum Table {
    /// `per_layer_token_embd`, (rows, width), shared across models via `Weak<QTensor>`.
    Gguf(Arc<QTensor>),
    Fp8(Arc<Fp8Table>),
    Afq(Arc<AfqTable>),
}

/// The n-gram block: the hash, its table, and the gate + dilated conv that turn the gathered rows
/// into a delta for every residual stream.
pub(crate) struct Ngram {
    hash: Hash,
    table: Table,
    /// Optional backing mmap `(map, base_offset, row_bytes)` for GGUF PLE tables, used for
    /// batched `MADV_WILLNEED` NVMe prefetch and `--no-page-cache` `MADV_DONTNEED` eviction.
    ple_mmap: Option<(Arc<memmap2::Mmap>, usize, usize)>,
    /// Embedding to one key per stream, (streams · hidden).
    key: Arc<dyn QuantMethod>,
    /// Embedding to one value shared by the streams, (hidden).
    value: Arc<dyn QuantMethod>,
    /// Per-stream RMS weights, (streams · hidden), f32, Gemma's 1 + w folded in by the converter.
    norm_query: Tensor,
    norm_key: Tensor,
    norm_conv: Tensor,
    /// Depthwise conv taps, (streams · hidden, kernel), bf16.
    conv: Tensor,
    eps: f64,
    /// Independently mountable, MVCC-versioned sparse N-gram & MoDE memory overlay (EngramEdit).
    /// Zero overhead when no banks are mounted (`!overlay.is_active()`).
    overlay: Arc<crate::memory::SparseMemoryOverlay>,
}

fn hash_fingerprint(hash: &Hash) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    let mut mix = |bytes: &[u8]| {
        for &b in bytes {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    };
    mix(&hash.eos.to_le_bytes());
    mix(&(hash.heads as u64).to_le_bytes());
    for &m in &hash.mult {
        mix(&m.to_le_bytes());
    }
    for &o in &hash.offset {
        mix(&o.to_le_bytes());
    }
    for &s in &hash.size {
        mix(&s.to_le_bytes());
    }
    format!("{h:016x}")
}

fn load_env_memory_overlay(
    expected_head_width: usize,
    hash: &Hash,
) -> Arc<crate::memory::SparseMemoryOverlay> {
    let overlay = Arc::new(crate::memory::SparseMemoryOverlay::new());
    let ple_fp = hash_fingerprint(hash);
    if let Ok(paths) = std::env::var("HANZO_MEMORY_BANKS") {
        for raw in paths.split(',').map(str::trim).filter(|s| !s.is_empty()) {
            let p = std::path::Path::new(raw);
            match crate::memory::MemoryBank::load_hmem(p) {
                Ok(bank) => {
                    if let Err(e) = bank.check_compatibility(expected_head_width, Some(&ple_fp)) {
                        tracing::warn!(
                            path = %p.display(),
                            error = %e,
                            "Rejected incompatible .hmem bank from HANZO_MEMORY_BANKS"
                        );
                        continue;
                    }
                    let id = bank.bank_id.clone();
                    let ns = bank.namespace.clone();
                    let rows = bank.rows.len();
                    let bytes = bank.estimated_bytes();
                    match overlay.mount(bank) {
                        Ok(rev) => tracing::info!(
                            bank_id = %id,
                            namespace = %ns,
                            mvcc_rev = rev,
                            sparse_rows = rows,
                            bytes,
                            ple_fp = %ple_fp,
                            path = %p.display(),
                            "Mounted Zen7 .hmem SparseMemoryOverlay bank"
                        ),
                        Err(e) => tracing::warn!(
                            path = %p.display(),
                            error = %e,
                            "Failed to mount .hmem bank"
                        ),
                    }
                }
                Err(e) => tracing::warn!(
                    path = %p.display(),
                    error = %e,
                    "Failed to load .hmem bank from HANZO_MEMORY_BANKS"
                ),
            }
        }
    }
    overlay
}

impl Ngram {
    /// Load the block at `blk.{layer}`.
    pub(crate) fn load<R: Read + Seek>(
        ct: &mut Content<'_, R>,
        hash: Hash,
        layer: usize,
        eps: f64,
        dev: &Device,
    ) -> Result<Self> {
        let ple_range = ct.tensor_mmap_range("per_layer_token_embd.weight");
        if let Some((ref map, first, end)) = ple_range {
            advise_ple_mmap_resident(map, first, end, "per_layer_token_embd.weight");
        }
        let table = ct.tensor_shared("per_layer_token_embd.weight", &Device::Cpu)?;
        let (rows, head_width) = table.shape().dims2()?;
        let row_bytes = (head_width / table.dtype().block_size()) * table.dtype().type_size();
        let ple_mmap = ple_range.map(|(map, first, _)| (map, first, row_bytes));
        let reach = hash.offset.last().zip(hash.size.last()).map(|(o, s)| o + s);
        if reach.is_none_or(|reach| reach > rows as u64) {
            bail!("n-gram table has {rows} rows; the hash reaches {reach:?}");
        }
        let overlay = load_env_memory_overlay(head_width, &hash);
        let mut get = |name: &str| ct.tensor(&format!("blk.{layer}.ple_{name}.weight"), dev);
        let training = hanzo_quant::projection::training();
        let wrap = |name: &str, q: QTensor| -> Result<Arc<dyn QuantMethod>> {
            let (out_dim, in_dim) = q.shape().dims2()?;
            let qmm = gguf_qmm(q)?;
            if training {
                Ok(hanzo_quant::projection::wrap(
                    &format!("layers.{layer}.ple.{name}"),
                    in_dim,
                    out_dim,
                    qmm,
                ))
            } else {
                Ok(qmm)
            }
        };
        Ok(Self {
            key: wrap("key_proj", get("key")?)?,
            value: wrap("value_proj", get("value")?)?,
            norm_query: get("norm_query")?.dequantize(dev)?,
            norm_key: get("norm_key")?.dequantize(dev)?,
            norm_conv: get("norm_conv")?.dequantize(dev)?,
            // The taps are bf16 parameters.
            conv: get("conv1d")?.dequantize(dev)?.to_dtype(DType::BF16)?,
            hash,
            table: Table::Gguf(table),
            ple_mmap,
            eps,
            overlay,
        })
    }

    /// The block at `vb` (`...ple`) of a safetensors checkpoint: `key_proj`/`value_proj` bf16
    /// GEMMs, the three Gemma norms as `1 + w` in f32, the depthwise conv `[c, 1, k]` as bf16
    /// taps `[c, k]`, and the table and hash given.
    pub(crate) fn new(
        vb: &hanzo_quant::ShardedVarBuilder,
        hash: Hash,
        table: Fp8Table,
        eps: f64,
    ) -> Result<Self> {
        let host = vb.clone().set_device(Device::Cpu);
        let key = host.get_unchecked_dtype("key_proj.weight", DType::F32)?;
        let value = host.get_unchecked_dtype("value_proj.weight", DType::F32)?;
        Self::new_with_quant(
            vb,
            hash,
            Table::Fp8(Arc::new(table)),
            eps,
            &None,
            false,
            key.dim(1)?,
            value.dim(0)?,
            key.dim(0)? / value.dim(0)?,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn new_with_quant(
        vb: &hanzo_quant::ShardedVarBuilder,
        hash: Hash,
        table: Table,
        eps: f64,
        quant: &Option<hanzo_quant::QuantizedConfig>,
        folded: bool,
        embed_dim: usize,
        hidden: usize,
        streams: usize,
    ) -> Result<Self> {
        let dev = vb.device().clone();
        let host = vb.clone().set_device(Device::Cpu);
        let w = |name: &str| host.get_unchecked_dtype(&format!("{name}.weight"), DType::F32);
        let gemma = |name: &str| -> Result<Tensor> {
            let t = w(name)?.to_device(&dev)?;
            if folded {
                Ok(t)
            } else {
                t + 1.0
            }
        };
        let conv_raw = w("conv1d")?;
        let conv = if conv_raw.dims().get(1) == Some(&1) {
            conv_raw.squeeze(1)?
        } else {
            conv_raw.squeeze(2)?
        }
        .to_dtype(DType::BF16)?
        .to_device(&dev)?;
        let head_width = match &table {
            Table::Gguf(t) => t.shape().dims2()?.1,
            Table::Fp8(t) => t.width,
            Table::Afq(t) => t.w_cols * (32 / t.bits as usize),
        };
        let overlay = load_env_memory_overlay(head_width, &hash);
        Ok(Self {
            key: hanzo_quant::linear_no_bias(
                embed_dim,
                streams * hidden,
                quant,
                vb.pp("key_proj"),
            )?,
            value: hanzo_quant::linear_no_bias(embed_dim, hidden, quant, vb.pp("value_proj"))?,
            norm_query: gemma("norm_query")?,
            norm_key: gemma("norm_key")?,
            norm_conv: gemma("norm_conv")?,
            conv,
            hash,
            table,
            ple_mmap: None,
            eps,
            overlay,
        })
    }

    /// Handle to this PLE block's MVCC [`crate::memory::SparseMemoryOverlay`].
    pub(crate) fn overlay(&self) -> &Arc<crate::memory::SparseMemoryOverlay> {
        &self.overlay
    }

    /// Deterministic hex fingerprint of this model's PLE hash parameters (`eos`, `heads`, `mult`,
    /// `offset`, `size`) for validating `.hmem` bank compatibility before mount.
    pub(crate) fn ple_hash_fingerprint(&self) -> String {
        hash_fingerprint(&self.hash)
    }

    /// Per-head embedding width of the immutable PLE table.
    pub(crate) fn head_width(&self) -> Result<usize> {
        match &self.table {
            Table::Gguf(t) => Ok(t.shape().dims2()?.1),
            Table::Fp8(t) => Ok(t.width),
            Table::Afq(t) => Ok(t.w_cols * (32 / t.bits as usize)),
        }
    }

    /// Hash `chunk` after `prior` into PLE table row indices (public helper for EngramEdit).
    pub(crate) fn hash_rows(&self, prior: &[u32], chunk: &[u32]) -> Vec<u32> {
        self.hash.rows(prior, chunk)
    }

    /// Number of PLE hash heads per token.
    pub(crate) fn num_heads(&self) -> usize {
        self.hash.size.len()
    }

    /// Gather the immutable base PLE embeddings `e_0` (`[seq, embed_dim]`, F32 CPU) and base
    /// `ple_value(e_0)` (`[seq, hidden]`, F32 CPU) without any mounted overlay applied.
    pub(crate) fn base_embed_and_value_f32(
        &self,
        prior: &[u32],
        chunk: &[u32],
        dev: &Device,
        dtype: DType,
    ) -> Result<(Tensor, Tensor)> {
        let rows = self.hash.rows(prior, chunk);
        let seq = chunk.len();
        let base = match &self.table {
            Table::Gguf(table) => {
                let no_pc = hanzo_ml::quantized::expert_stream::no_page_cache();
                #[cfg(unix)]
                if !no_pc {
                    if let Some((ref map, base, row_bytes)) = self.ple_mmap {
                        advise_ple_rows_batch(map, base, row_bytes, &rows, libc::MADV_WILLNEED);
                    }
                }
                let row_t =
                    Tensor::from_vec(rows.clone(), (1, seq, self.hash.size.len()), &Device::Cpu)?;
                let gathered = table
                    .embedding(&row_t)?
                    .reshape((1, seq, ()))?
                    .to_device(dev)?;
                #[cfg(unix)]
                if no_pc {
                    if let Some((ref map, base, row_bytes)) = self.ple_mmap {
                        advise_ple_rows_batch(map, base, row_bytes, &rows, libc::MADV_DONTNEED);
                    }
                }
                gathered
            }
            Table::Fp8(table) => {
                let bytes = table.bytes(&rows)?;
                Tensor::from_raw_buffer(
                    &bytes,
                    DType::F8E4M3,
                    &[1, seq, self.hash.size.len() * table.width],
                    &Device::Cpu,
                )?
                .to_device(dev)?
                .to_dtype(DType::F32)?
                .affine(f64::from(table.scale), 0.0)?
                .to_dtype(DType::BF16)?
            }
            Table::Afq(table) => table.gather_dequant(&rows, &self.hash.offset, 1, seq, dev)?,
        };
        let v = self.value.forward(&base.to_dtype(dtype)?)?;
        let e_cpu = base
            .squeeze(0)?
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?;
        let v_cpu = v
            .squeeze(0)?
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?;
        Ok((e_cpu, v_cpu))
    }

    /// Recover `(w_key [c, embed_dim], w_value [hidden, embed_dim], norm_query [c], norm_key [c])`
    /// as F32 CPU tensors for closed-form per-stream PLE gate and null-space compilation.
    pub(crate) fn key_value_norm_weights_f32(
        &self,
        dev: &Device,
        dtype: DType,
    ) -> Result<(Tensor, Tensor, Tensor, Tensor)> {
        let embed_dim = self.head_width()? * self.hash.size.len();
        let eye = Tensor::eye(embed_dim, dtype, dev)?;
        let w_key = self
            .key
            .forward(&eye)?
            .t()?
            .contiguous()?
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?;
        let w_val = self
            .value
            .forward(&eye)?
            .t()?
            .contiguous()?
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?;
        let nq = self
            .norm_query
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?;
        let nk = self
            .norm_key
            .to_dtype(DType::F32)?
            .to_device(&Device::Cpu)?;
        Ok((w_key, w_val, nq, nk))
    }

    /// The conv history a sequence carries: (channels, rows), rows = (kernel - 1) · dilation, and
    /// the dilation is the n-gram order.
    pub(crate) fn history(&self) -> Result<(usize, usize)> {
        let (channels, kernel) = self.conv.dims2()?;
        Ok((channels, (kernel - 1) * self.hash.order()))
    }

    /// Number of preceding tokens read by the n-gram hash (`ngram_size - 1`).
    #[inline]
    pub(crate) fn prior_len(&self) -> usize {
        self.hash.order().saturating_sub(1)
    }

    /// The side pool that carries the history across forwards: conv only, in `dtype`; served,
    /// that is the model dtype.
    pub(crate) fn pool(&self, dtype: DType) -> Result<RecurrentLayerConfig> {
        let (conv_dim, conv_width) = self.history()?;
        Ok(RecurrentLayerConfig {
            conv_dim,
            conv_width,
            state_dims: Vec::new(),
            conv_dtype: dtype,
            state_dtype: dtype,
        })
    }

    /// Hash each sequence's chunk against the tokens before it and gather its rows:
    /// (batch, seq, rows · width), f32 on `dev`.
    pub(crate) fn embed(
        &self,
        prior: &[Vec<u32>],
        ids: &[Vec<u32>],
        dev: &Device,
    ) -> Result<Tensor> {
        self.embed_selected(prior, ids, dev, None)
    }

    /// Same as [`Self::embed`], applying sparse overlay deltas from an already-pinned
    /// [`crate::memory::OverlaySelection`] (sharing immutable snapshot, tenant authorization,
    /// `top_k_banks`, and contextual MoDE routing with [`Self::forward_with_selection`]).
    pub(crate) fn embed_selected(
        &self,
        prior: &[Vec<u32>],
        ids: &[Vec<u32>],
        dev: &Device,
        selection: Option<&crate::memory::OverlaySelection>,
    ) -> Result<Tensor> {
        let seq = ids.first().map_or(0, Vec::len);
        if prior.len() != ids.len() || ids.iter().any(|c| c.len() != seq) {
            bail!("n-gram embed needs one prior per sequence and equal chunk lengths");
        }
        let rows: Vec<u32> = prior
            .iter()
            .zip(ids)
            .flat_map(|(p, c)| self.hash.rows(p, c))
            .collect();
        let base = match &self.table {
            Table::Gguf(table) => {
                let no_pc = hanzo_ml::quantized::expert_stream::no_page_cache();
                #[cfg(unix)]
                if !no_pc {
                    if let Some((ref map, base, row_bytes)) = self.ple_mmap {
                        advise_ple_rows_batch(map, base, row_bytes, &rows, libc::MADV_WILLNEED);
                    }
                }
                let row_t = Tensor::from_vec(
                    rows.clone(),
                    (ids.len(), seq, self.hash.size.len()),
                    &Device::Cpu,
                )?;
                let gathered = table
                    .embedding(&row_t)?
                    .reshape((ids.len(), seq, ()))?
                    .to_device(dev)?;
                #[cfg(unix)]
                if no_pc {
                    if let Some((ref map, base, row_bytes)) = self.ple_mmap {
                        advise_ple_rows_batch(map, base, row_bytes, &rows, libc::MADV_DONTNEED);
                    }
                }
                gathered
            }
            // 16 x 160 bytes of E4M3 per token go up; the device dequantizes and rounds once to
            // bf16, as the served dequant kernel stores f32(fp8) · f32(scale).
            Table::Fp8(table) => {
                let bytes = table.bytes(&rows)?;
                let raw = Tensor::from_raw_buffer(
                    &bytes,
                    DType::F8E4M3,
                    &[
                        ids.len(),
                        seq,
                        rows.len() / ids.len().max(1) / seq.max(1) * table.width,
                    ],
                    &Device::Cpu,
                )?;
                // Metal has no E4M3 cast kernel: widen on the host there. Every other device
                // casts after the upload.
                let wide = if dev.is_metal() {
                    raw.to_dtype(DType::F32)?.to_device(dev)?
                } else {
                    raw.to_device(dev)?.to_dtype(DType::F32)?
                };
                wide.affine(f64::from(table.scale), 0.0)?
                    .to_dtype(DType::BF16)?
            }
            Table::Afq(table) => {
                table.gather_dequant(&rows, &self.hash.offset, ids.len(), seq, dev)?
            }
        };
        if let Some(sel) = selection {
            if sel.snapshot.is_active() {
                let head_width = self.head_width()?;
                if let Some(delta) = sel.snapshot.eval_row_deltas_selected(
                    sel,
                    &rows,
                    self.hash.size.len(),
                    head_width,
                    ids.len(),
                    seq,
                    dev,
                )? {
                    return base.add(&delta.to_dtype(base.dtype())?);
                }
            }
        } else if self.overlay.is_active() {
            let head_width = self.head_width()?;
            if let Some(delta) = self.overlay.eval_row_deltas(
                &rows,
                self.hash.size.len(),
                head_width,
                ids.len(),
                seq,
                None,
                0,
                dev,
            )? {
                return base.add(&delta.to_dtype(base.dtype())?);
            }
        }
        Ok(base)
    }

    /// Gather n-gram rows and apply an optional MVCC-pinned `hanzo_ml::ple_ngram::SparseMemoryOverlay`
    /// without mutating or copying the immutable base PLE table. When `overlay` is `None` or no
    /// queried row hits the overlay, returns the exact baseline `embed` tensor.
    pub(crate) fn embed_with_overlay(
        &self,
        prior: &[Vec<u32>],
        ids: &[Vec<u32>],
        overlay: Option<(&hanzo_ml::ple_ngram::SparseMemoryOverlay, u32)>,
        dev: &Device,
    ) -> Result<Tensor> {
        let base = self.embed(prior, ids, dev)?;
        let Some((ov, pinned_rev)) = overlay else {
            return Ok(base);
        };
        let seq = ids.first().map_or(0, Vec::len);
        if ids.is_empty() || seq == 0 {
            return Ok(base);
        }
        let rows: Vec<u32> = prior
            .iter()
            .zip(ids)
            .flat_map(|(p, c)| self.hash.rows(p, c))
            .collect();
        let total_heads = self.hash.size.len();
        let embed_width = base.dim(2)?;
        if total_heads == 0 || !embed_width.is_multiple_of(total_heads) {
            bail!("n-gram embed width {embed_width} is not divisible by head count {total_heads}");
        }
        let row_width = embed_width / total_heads;
        let flat = base.reshape((rows.len(), row_width))?;
        let patched = ov.apply_to_gathered(&rows, pinned_rev, &flat)?;
        patched.reshape((ids.len(), seq, embed_width))
    }

    /// The raw table bytes of `chunk`'s rows (tests).
    #[cfg(test)]
    pub(crate) fn row_bytes(&self, prior: &[u32], chunk: &[u32]) -> Result<Vec<u8>> {
        match &self.table {
            Table::Fp8(t) => t.bytes(&self.hash.rows(prior, chunk)),
            Table::Gguf(_) | Table::Afq(_) => bail!("row bytes of a non-FP8 table"),
        }
    }

    /// The hash's table rows of `chunk` after `prior`.
    #[cfg(test)]
    pub(crate) fn rows(&self, prior: &[u32], chunk: &[u32]) -> Vec<u32> {
        self.hash.rows(prior, chunk)
    }

    /// The delta for streams `x` (batch, seq, streams, hidden) from embeddings `e` (batch, seq,
    /// width), advancing the conv history in `cache`. The delta is f32:
    /// the served graph adds it to the streams inside one kernel and rounds only the sum.
    ///
    /// Numerics follow the served kernels (the fused inductor reduction
    /// `triton_red_fused_..._sigmoid_sign_sqrt_...`): key and value are bf16 GEMMs; both norms,
    /// their dot product and the gate stay f32; `gate · value` is stored (and normed from its
    /// unrounded square sum); the norm is stored; the conv (f32 accumulate) is stored, then its
    /// silu. With f32 activations every rounding is a no-op.
    pub(crate) fn forward(
        &self,
        x: &Tensor,
        e: &Tensor,
        cache: &mut GdnLayerCache,
    ) -> Result<Tensor> {
        self.forward_probed(x, e, cache, None)
    }

    /// Same as [`Self::forward`], consuming an already-pinned [`crate::memory::OverlaySelection`]
    /// so sparse rows and low-rank `ple_value` deltas execute from the exact same snapshot,
    /// tenant scope, and contextual/top-k MoDE selection without redundant host transfers.
    pub(crate) fn forward_with_selection(
        &self,
        x: &Tensor,
        e: &Tensor,
        cache: &mut GdnLayerCache,
        selection: Option<&crate::memory::OverlaySelection>,
    ) -> Result<Tensor> {
        self.forward_inner(x, e, cache, None, selection)
    }

    /// [`Self::forward`], noting each stored stage in `probe` when given (for the goldens).
    pub(crate) fn forward_probed(
        &self,
        x: &Tensor,
        e: &Tensor,
        cache: &mut GdnLayerCache,
        probe: Option<&mut Vec<(&'static str, Tensor)>>,
    ) -> Result<Tensor> {
        self.forward_inner(x, e, cache, probe, None)
    }

    /// Differentiable per-token mean PLE gate `[b, s]` in F32 (averaged across residual streams),
    /// matching the exact gate formula in [`Self::forward_inner`] for discriminative routing loss.
    pub(crate) fn differentiable_gate(&self, x: &Tensor, e: &Tensor) -> Result<Tensor> {
        let (b, s, n, h) = x.dims4()?;
        let dtype = x.dtype();
        let e = e.to_dtype(dtype)?;
        let key = self
            .key
            .forward(&e)?
            .to_dtype(DType::F32)?
            .reshape((b, s, n, h))?;
        let kn = norm_f32(&key, &self.norm_key, self.eps)?;
        let qn = norm_f32(&x.to_dtype(DType::F32)?, &self.norm_query, self.eps)?;
        let scale = (1.0 / (h as f64).sqrt()) as f32;
        let score = (kn * qn)?
            .sum_keepdim(D::Minus1)?
            .affine(f64::from(scale), 0.0)?;
        let gate = sigmoid(&(score.sign()? * score.abs()?.maximum(1e-6)?.sqrt()?)?)?;
        gate.squeeze(D::Minus1)?.mean(D::Minus1)
    }

    fn forward_inner(
        &self,
        x: &Tensor,
        e: &Tensor,
        cache: &mut GdnLayerCache,
        mut probe: Option<&mut Vec<(&'static str, Tensor)>>,
        selection: Option<&crate::memory::OverlaySelection>,
    ) -> Result<Tensor> {
        let no_probe = probe.is_none();
        let mut note = |name: &'static str, t: &Tensor| {
            if let Some(p) = probe.as_mut() {
                p.push((name, t.clone()));
            }
        };
        let (b, s, n, h) = x.dims4()?;
        let dtype = x.dtype();
        let e = e.to_dtype(dtype)?;
        let value_overlay_delta = if let Some(sel) = selection {
            if sel.snapshot.has_value_proj_delta {
                sel.snapshot.eval_value_proj_delta_selected(sel, &e, h)?
            } else {
                None
            }
        } else if self.overlay.is_active() {
            let snap = self.overlay.snapshot()?;
            if snap.has_value_proj_delta {
                let h_tok = if snap.has_contextual_gate {
                    Some(x.to_dtype(DType::F32)?.mean(2)?)
                } else {
                    None
                };
                let sel = snap.select_banks_from_device_hidden(
                    h_tok.as_ref(),
                    b * s,
                    None,
                    &crate::memory::RequestMemoryScope::all(),
                )?;
                snap.eval_value_proj_delta_selected(&sel, &e, h)?
            } else {
                None
            }
        } else {
            None
        };
        let tracks_grad = x.track_op()
            || e.track_op()
            || value_overlay_delta.as_ref().is_some_and(Tensor::track_op);
        if no_probe && !tracks_grad && !x.device().is_cpu() {
            let key_q = self
                .key
                .forward(&e)?
                .to_dtype(dtype)?
                .reshape((b, s, n, h))?;
            let mut value_q = self.value.forward(&e)?.to_dtype(dtype)?;
            if let Some(ref dv) = value_overlay_delta {
                value_q = value_q.add(&dv.to_dtype(dtype)?)?;
            }
            if let Some((gv_q, u_q)) = hanzo_ml::ple_ngram::try_ple_gate_norm(
                x,
                &key_q,
                &value_q,
                &self.norm_query,
                &self.norm_key,
                &self.norm_conv,
                self.eps as f32,
            )? {
                let (c, rows) = self.history()?;
                if cache.conv_state.dims3()? != (b, c, rows) {
                    bail!(
                        "n-gram conv state is {:?}, expected ({b}, {c}, {rows})",
                        cache.conv_state.dims()
                    );
                }
                let has_state = cache.seqlen_offset > 0;
                let record_trail = cache.trail.is_some();
                let u_3d = u_q.reshape((b, s, c))?;
                let gv_3d = gv_q.reshape((b, s, c))?;
                if let Some((delta_3d, state_out, trail_opt)) =
                    hanzo_ml::ple_ngram::try_ple_dilated_conv_silu_add(
                        &u_3d,
                        &gv_3d,
                        &self.conv,
                        &cache.conv_state,
                        self.hash.order(),
                        has_state,
                        record_trail,
                    )?
                {
                    if let (Some(trail), Some(trail_t)) = (cache.trail.as_mut(), trail_opt) {
                        trail.conv = (0..s)
                            .map(|t| trail_t.narrow(0, t, 1)?.squeeze(0))
                            .collect::<Result<Vec<_>>>()?;
                    }
                    cache.conv_state = state_out.to_dtype(cache.conv_state.dtype())?;
                    cache.seqlen_offset += s;
                    return delta_3d.reshape((b, s, n, h));
                }
            }
        }
        let store = |t: &Tensor| -> Result<Tensor> { t.to_dtype(dtype)?.to_dtype(DType::F32) };
        let key = store(&self.key.forward(&e)?)?.reshape((b, s, n, h))?;
        let mut value_raw = self.value.forward(&e)?;
        if let Some(ref dv) = value_overlay_delta {
            value_raw = value_raw.add(&dv.to_dtype(value_raw.dtype())?)?;
        }
        let value = store(&value_raw)?;
        note("key", &key);
        note("value", &value);
        let kn = norm_f32(&key, &self.norm_key, self.eps)?;
        let qn = norm_f32(&x.to_dtype(DType::F32)?, &self.norm_query, self.eps)?;
        let scale = (1.0 / (h as f64).sqrt()) as f32;
        let score = (kn * qn)?
            .sum_keepdim(D::Minus1)?
            .affine(f64::from(scale), 0.0)?;
        let gate = sigmoid(&(score.sign()? * score.abs()?.maximum(1e-6)?.sqrt()?)?)?;
        let gv_f = gate.broadcast_mul(&value.unsqueeze(2)?)?;
        let gv = store(&gv_f)?;
        note("gv", &gv);
        let ssq = gv_f.sqr()?.sum_keepdim(D::Minus1)?;
        let rstd = ((ssq / h as f64)? + self.eps)?.sqrt()?.recip()?;
        let u = gv
            .broadcast_mul(&rstd)?
            .broadcast_mul(&self.norm_conv.to_dtype(DType::F32)?.reshape((n, h))?)?
            .to_dtype(dtype)?
            .reshape((b, s, n * h))?;
        note("nrm", &u);
        let c = self.conv(&u, cache)?.to_dtype(DType::F32)?;
        note("conv", &c);
        (gv.reshape((b, s, n * h))? + c)?.reshape((b, s, n, h))
    }

    /// silu of the causal depthwise conv over `u` (batch, seq, channels) with taps at t, t-d, ...,
    /// t-(k-1)·d, reading the history in `cache` and leaving the last (k-1)·d inputs there. The
    /// conv accumulates in f32 and is rounded to `u`'s dtype, then the silu is rounded again, as
    /// the eager bf16 `F.conv1d` then `F.silu` store them.
    fn conv(&self, u: &Tensor, cache: &mut GdnLayerCache) -> Result<Tensor> {
        let (b, s, _) = u.dims3()?;
        let (c, rows) = self.history()?;
        let (k, d) = (self.conv.dim(1)?, self.hash.order());
        if cache.conv_state.dims3()? != (b, c, rows) {
            bail!(
                "n-gram conv state is {:?}, expected ({b}, {c}, {rows})",
                cache.conv_state.dims()
            );
        }
        if cache.seqlen_offset == 0 {
            // A new sequence starts from an empty history.
            cache.conv_state = cache.conv_state.zeros_like()?;
        }
        cache.trail_conv(u)?;
        // (batch, rows + seq, channels): the carried history, then this chunk.
        let history = Tensor::cat(
            &[&cache.conv_state.to_dtype(u.dtype())?.transpose(1, 2)?, u],
            1,
        )?;
        cache.conv_state = history.narrow(1, s, rows)?.transpose(1, 2)?.contiguous()?;
        cache.seqlen_offset += s;
        // out_t = Σ_j w_j ⊙ history[t + j·d].
        let history = history.to_dtype(DType::F32)?;
        let w = self.conv.to_dtype(DType::F32)?;
        let mut out = history.narrow(1, 0, s)?.broadcast_mul(&w.i((.., 0))?)?;
        for j in 1..k {
            out = (out + history.narrow(1, j * d, s)?.broadcast_mul(&w.i((.., j))?)?)?;
        }
        let out = out.to_dtype(u.dtype())?.to_dtype(DType::F32)?;
        hanzo_nn::ops::silu(&out)?.to_dtype(u.dtype())
    }
}

/// Native MoDE (Mixture of Diverse Experts) serving session binding `ModeBankRegistry`
/// to `CacheProvenance.overlay_rev` so every bank composition, live update, rollback,
/// or private-namespace mount atomically isolates hybrid KV + GDN + Conv1D prefix caches
/// over a single immutable Zen 7 resident backbone.
#[derive(Clone, Debug)]
pub struct ModeServingSession {
    registry: hanzo_ml::ple_ngram::ModeBankRegistry,
}

impl ModeServingSession {
    pub fn new(row_width: usize, dtype: DType, device: &Device) -> Self {
        Self {
            registry: hanzo_ml::ple_ngram::ModeBankRegistry::new(row_width, dtype, device),
        }
    }

    pub fn registry(&self) -> &hanzo_ml::ple_ngram::ModeBankRegistry {
        &self.registry
    }

    pub fn registry_mut(&mut self) -> &mut hanzo_ml::ple_ngram::ModeBankRegistry {
        &mut self.registry
    }

    /// Route a capability profile (`zen7`, `zen7-coder`, `zen7-cyber`, `zen7-science`) +
    /// optional authorized private namespaces, compose the authorized banks into an atomic
    /// MVCC `SparseMemoryOverlay`, and stamp `CacheProvenance.overlay_rev`.
    pub fn bind_request(
        &mut self,
        profile: &str,
        authorized_private_ns: &[&str],
        base_provenance: &crate::kv_cache::CacheProvenance,
    ) -> Result<(
        crate::kv_cache::CacheProvenance,
        hanzo_ml::ple_ngram::ModeVerificationReport,
    )> {
        let banks = self.registry.route(profile, authorized_private_ns);
        self.compose_banks(&banks, authorized_private_ns, base_provenance)
    }

    /// Compose an explicit set of named banks under strict private-namespace authorization
    /// and stamp `CacheProvenance.overlay_rev` with the new monotone composition revision.
    pub fn compose_banks(
        &mut self,
        bank_names: &[String],
        authorized_private_ns: &[&str],
        base_provenance: &crate::kv_cache::CacheProvenance,
    ) -> Result<(
        crate::kv_cache::CacheProvenance,
        hanzo_ml::ple_ngram::ModeVerificationReport,
    )> {
        let report = self.registry.compose(bank_names, authorized_private_ns)?;
        let mut prov = base_provenance.clone();
        prov.overlay_rev = (report.overlay_revision > 0).then_some(report.overlay_revision);
        Ok((prov, report))
    }

    /// Return the active MVCC `(overlay, pinned_revision)` snapshot for `Ngram::embed_with_overlay`.
    pub fn snapshot(&self) -> Option<(&hanzo_ml::ple_ngram::SparseMemoryOverlay, u32)> {
        self.registry.snapshot()
    }

    /// Unmount all active banks and restore exact baseline `CacheProvenance` (`overlay_rev = None`).
    pub fn unmount(
        &mut self,
        base_provenance: &crate::kv_cache::CacheProvenance,
    ) -> crate::kv_cache::CacheProvenance {
        self.registry.unmount();
        let mut prov = base_provenance.clone();
        prov.overlay_rev = None;
        prov
    }
}

/// RMS norm over each stream of `x` (.., streams, hidden) with that stream's slice of `w`
/// (streams · hidden), in f32 and not rounded (the served gate kernel keeps it in registers).
fn norm_f32(x: &Tensor, w: &Tensor, eps: f64) -> Result<Tensor> {
    let (n, h) = (x.dim(D::Minus2)?, x.dim(D::Minus1)?);
    let f = x.to_dtype(DType::F32)?;
    let rstd = (f.sqr()?.mean_keepdim(D::Minus1)? + eps)?.sqrt()?.recip()?;
    f.broadcast_mul(&rstd)?
        .broadcast_mul(&w.to_dtype(DType::F32)?.reshape((n, h))?)
}

/// The block in plain f64 loops, one sequence from an empty history.
#[cfg(test)]
mod reference {
    pub(super) struct Weights {
        /// (streams · hidden, width)
        pub(super) key: Vec<f64>,
        /// (hidden, width)
        pub(super) value: Vec<f64>,
        /// (streams · hidden) each
        pub(super) norm_query: Vec<f64>,
        pub(super) norm_key: Vec<f64>,
        pub(super) norm_conv: Vec<f64>,
        /// (streams · hidden, kernel)
        pub(super) conv: Vec<f64>,
    }

    fn rms(x: &[f64], w: &[f64], eps: f64) -> Vec<f64> {
        // x / sqrt(mean(x²) + eps) · w
        let r = (x.iter().map(|v| v * v).sum::<f64>() / x.len() as f64 + eps).sqrt();
        x.iter().zip(w).map(|(v, w)| v / r * w).collect()
    }

    fn matvec(m: &[f64], x: &[f64]) -> Vec<f64> {
        m.chunks(x.len())
            .map(|row| row.iter().zip(x).map(|(a, b)| a * b).sum())
            .collect()
    }

    /// Δ (seq, streams · hidden) and the history left behind ((k-1)·d, streams · hidden) for
    /// streams `x` (seq, streams · hidden) and embeddings `e` (seq, width).
    #[allow(clippy::too_many_arguments)]
    pub(super) fn block(
        w: &Weights,
        x: &[f64],
        e: &[f64],
        streams: usize,
        hidden: usize,
        width: usize,
        dilation: usize,
        eps: f64,
    ) -> (Vec<f64>, Vec<f64>) {
        let c = streams * hidden;
        let seq = e.len() / width;
        let kernel = w.conv.len() / c;
        let (mut v, mut u) = (vec![0.0; seq * c], vec![0.0; seq * c]);
        for t in 0..seq {
            // key and value of e_t; per stream, gate = σ(sign(s)·sqrt(max(|s|, 1e-6))) with
            // s = norm(k)·norm(q)/√hidden, v = gate · value, u = norm(v).
            let et = &e[t * width..(t + 1) * width];
            let key = matvec(&w.key, et);
            let value = matvec(&w.value, et);
            for st in 0..streams {
                let at = st * hidden..(st + 1) * hidden;
                let k = rms(&key[at.clone()], &w.norm_key[at.clone()], eps);
                let q = rms(&x[t * c..][at.clone()], &w.norm_query[at.clone()], eps);
                let score =
                    k.iter().zip(&q).map(|(a, b)| a * b).sum::<f64>() / (hidden as f64).sqrt();
                let sign = if score > 0.0 {
                    1.0
                } else if score < 0.0 {
                    -1.0
                } else {
                    0.0
                };
                let gate = 1.0 / (1.0 + (-sign * score.abs().max(1e-6).sqrt()).exp());
                let row = t * c + st * hidden;
                for i in 0..hidden {
                    v[row + i] = gate * value[i];
                }
                let normed = rms(&v[row..row + hidden], &w.norm_conv[at], eps);
                u[row..row + hidden].copy_from_slice(&normed);
            }
        }
        // F.conv1d over [zeros((k-1)·d) ++ u], dilation d, then silu.
        let rows = (kernel - 1) * dilation;
        let past = |i: usize, ch: usize| {
            if i < rows {
                0.0
            } else {
                u[(i - rows) * c + ch]
            }
        };
        let mut delta = vec![0.0; seq * c];
        for t in 0..seq {
            for ch in 0..c {
                let a: f64 = (0..kernel)
                    .map(|j| w.conv[ch * kernel + j] * past(t + j * dilation, ch))
                    .sum();
                delta[t * c + ch] = v[t * c + ch] + a / (1.0 + (-a).exp());
            }
        }
        // The next state is the last (k-1)·d inputs.
        let history = (seq..seq + rows)
            .flat_map(|i| (0..c).map(move |ch| (i, ch)))
            .map(|(i, ch)| past(i, ch))
            .collect();
        (delta, history)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::io::Cursor;

    use hanzo_ml::quantized::{gguf_file, GgmlDType};
    use rand::{rngs::StdRng, Rng, SeedableRng};

    use super::reference::{block, Weights};
    use super::*;
    use crate::kv_cache::{HybridCache, HybridCacheConfig, HybridLayerCache, HybridLayerType};
    use crate::models::gdn::{forward_pooled, GdnTrail, PoolSlots};

    // A tiny hash small enough to evaluate by hand: order 3, two heads per order.
    const EOS: u32 = 9;
    const MULT: [u64; 3] = [3, 5, 7];
    const SIZE: [u64; 4] = [11, 13, 17, 19];
    const OFFSET: [u64; 4] = [0, 11, 24, 41];
    const HEADS: u32 = 2;
    // The block around it: 3 streams of 8, table rows of 3 (so 12-wide embeddings), kernel 4.
    const STREAMS: usize = 3;
    const HIDDEN: usize = 8;
    const ROW: usize = 3;
    const WIDTH: usize = 4 * ROW;
    const KERNEL: usize = 4;
    const EPS: f64 = 1e-6;

    fn metadata(
        eos: u32,
        heads: u32,
        mult: &[u64],
        offset: &[u64],
        size: &[u64],
    ) -> HashMap<String, gguf_file::Value> {
        use gguf_file::Value;
        let u64s = |v: &[u64]| Value::Array(v.iter().map(|&x| Value::U64(x)).collect());
        HashMap::from([
            ("zen6.ple.ngram_size".into(), Value::U32(mult.len() as u32)),
            ("zen6.ple.heads_per_ngram".into(), Value::U32(heads)),
            ("zen6.ple.eos_token_id".into(), Value::U32(eos)),
            ("zen6.ple.layer_multipliers".into(), u64s(mult)),
            ("zen6.ple.head_offsets".into(), u64s(offset)),
            ("zen6.ple.head_vocab_sizes".into(), u64s(size)),
        ])
    }

    fn hash_of(md: &HashMap<String, gguf_file::Value>) -> Result<Hash> {
        Hash::from_gguf(&ContentMetadata {
            path_prefix: "zen6",
            metadata: md,
        })
    }

    fn tiny() -> Result<Hash> {
        hash_of(&metadata(EOS, HEADS, &MULT, &OFFSET, &SIZE))
    }

    /// The header of the Qwen3.8-Flash-Next UD-IQ4_XS GGUF.
    fn real() -> Result<Hash> {
        hash_of(&metadata(
            248044,
            8,
            &[23703573157769, 20109073645365, 8052911324071],
            &[
                0, 20000003, 40000026, 60000059, 80000106, 100000165, 120000228, 140000297,
                160000374, 180000455, 200000548, 220000655, 240000802, 260000955, 280001114,
                300001275,
            ],
            &[
                20000003, 20000023, 20000033, 20000047, 20000059, 20000063, 20000069, 20000077,
                20000081, 20000093, 20000107, 20000147, 20000153, 20000159, 20000161, 20000171,
            ],
        ))
    }

    /// Row ids worked out from the formula. [2, 4] after an empty prior reads EOS EOS 2 4:
    ///   t=0: 2·3 ^ 9·5 = 43 -> 43%11, 43%13+11;  43 ^ 9·7 = 20 -> 20%17+24, 20%19+41
    ///   t=1: 4·3 ^ 2·5 = 6  -> 6%11,  6%13+11;   6 ^ 9·7 = 57  -> 57%17+24, 57%19+41
    #[test]
    fn hash_rows_by_hand() -> Result<()> {
        assert_eq!(tiny()?.rows(&[], &[2, 4]), [10, 15, 27, 42, 6, 17, 30, 41]);
        Ok(())
    }

    /// An EOS cuts off the tokens before it for the positions after it, not for itself.
    #[test]
    fn hash_eos_rule() -> Result<()> {
        let hash = tiny()?;
        // [1, 9] at t=1 reads EOS 1 9, with the 1 intact:
        //   9·3 ^ 1·5 = 30 -> 30%11, 30%13+11;  30 ^ 9·7 = 33 -> 33%17+24, 33%19+41
        assert_eq!(hash.rows(&[], &[1, 9])[4..], [8, 15, 40, 55]);
        // After 3 1 9, the 4 reads EOS EOS 4, exactly as at the start of a sequence:
        //   4·3 ^ 9·5 = 33 -> 33%11, 33%13+11;  33 ^ 9·7 = 30 -> 30%17+24, 30%19+41
        let fresh = hash.rows(&[], &[4]);
        assert_eq!(fresh, [0, 18, 37, 52]);
        assert_eq!(hash.rows(&[3], &[1, 9, 4])[8..], fresh[..]);
        Ok(())
    }

    /// The shipped constants load, chain, are prime, stay inside the 320001536-row table, and hash
    /// [9707, 11, 1879] as the plain XOR-of-products rule does; for instance
    /// row 0 of the last token is (1879·m0 ^ 11·m1) % 20000003 = 6380558.
    #[test]
    fn hash_real_constants() -> Result<()> {
        let hash = real()?;
        assert!(hash
            .size
            .iter()
            .all(|&p| p > 1 && (2..).take_while(|d| d * d <= p).all(|d| p % d != 0)));
        assert!(hash.offset[15] + hash.size[15] <= 320001536);
        assert_eq!(
            hash.rows(&[], &[9707, 11, 1879])[32..],
            [
                6380558, 26411572, 56460672, 78566983, 94693008, 106742196, 124822692, 148942556,
                164226950, 190352573, 210933682, 238908951, 242182004, 265475238, 299910982,
                312121804
            ]
        );
        // Tables that do not sit end to end are refused.
        let mut broken = OFFSET;
        broken[2] += 1;
        assert!(hash_of(&metadata(EOS, HEADS, &MULT, &broken, &SIZE)).is_err());
        Ok(())
    }

    /// Cutting a sequence into (prior, chunk) anywhere gives the rows of one pass, whether the
    /// prior is the whole prefix or just its last two tokens.
    #[test]
    fn hash_split_anywhere() -> Result<()> {
        let hash = real()?;
        let mut rng = StdRng::seed_from_u64(7);
        let seq: Vec<u32> = (0..40)
            .map(|_| {
                if rng.random_range(0..4) == 0 {
                    248044
                } else {
                    rng.random_range(0..248320)
                }
            })
            .collect();
        let whole = hash.rows(&[], &seq);
        let per = hash.size.len();
        for at in 0..=seq.len() {
            let tail = &whole[at * per..];
            assert_eq!(hash.rows(&seq[..at], &seq[at..]), tail, "split at {at}");
            assert_eq!(
                hash.rows(&seq[at.saturating_sub(2)..at], &seq[at..]),
                tail,
                "split at {at}, two-token prior"
            );
        }
        Ok(())
    }

    fn uniform(rng: &mut StdRng, len: usize, lo: f32, hi: f32) -> Vec<f32> {
        (0..len).map(|_| rng.random_range(lo..hi)).collect()
    }

    fn wide(v: &[f32]) -> Vec<f64> {
        v.iter().map(|&x| f64::from(x)).collect()
    }

    /// A GGUF holding the tiny block at `blk.1`, loaded the way a model loads it, with the same
    /// weights for the reference.
    fn fixture(seed: u64) -> Result<(Ngram, Weights)> {
        let dev = Device::Cpu;
        let mut rng = StdRng::seed_from_u64(seed);
        let c = STREAMS * HIDDEN;
        let rows = (OFFSET[3] + SIZE[3]) as usize;
        // bf16-exact taps, so the load-time bf16 cast is lossless and the reference sees them too.
        let conv = Tensor::from_vec(uniform(&mut rng, c * KERNEL, -0.5, 0.5), (c, KERNEL), &dev)?
            .to_dtype(DType::BF16)?
            .to_dtype(DType::F32)?;
        let tensors = [
            (
                "per_layer_token_embd",
                Tensor::from_vec(uniform(&mut rng, rows * ROW, -1.0, 1.0), (rows, ROW), &dev)?,
            ),
            (
                "blk.1.ple_key",
                Tensor::from_vec(uniform(&mut rng, c * WIDTH, -0.5, 0.5), (c, WIDTH), &dev)?,
            ),
            (
                "blk.1.ple_value",
                Tensor::from_vec(
                    uniform(&mut rng, HIDDEN * WIDTH, -0.5, 0.5),
                    (HIDDEN, WIDTH),
                    &dev,
                )?,
            ),
            (
                "blk.1.ple_norm_query",
                Tensor::from_vec(uniform(&mut rng, c, 0.7, 1.3), c, &dev)?,
            ),
            (
                "blk.1.ple_norm_key",
                Tensor::from_vec(uniform(&mut rng, c, 0.7, 1.3), c, &dev)?,
            ),
            (
                "blk.1.ple_norm_conv",
                Tensor::from_vec(uniform(&mut rng, c, 0.7, 1.3), c, &dev)?,
            ),
            ("blk.1.ple_conv1d", conv),
        ];
        let flat = |i: usize| -> Result<Vec<f64>> {
            Ok(wide(&tensors[i].1.flatten_all()?.to_vec1::<f32>()?))
        };
        let weights = Weights {
            key: flat(1)?,
            value: flat(2)?,
            norm_query: flat(3)?,
            norm_key: flat(4)?,
            norm_conv: flat(5)?,
            conv: flat(6)?,
        };

        let quantized = tensors
            .iter()
            .map(|(name, t)| -> Result<(String, QTensor)> {
                Ok((
                    format!("{name}.weight"),
                    QTensor::quantize(t, GgmlDType::F32)?,
                ))
            })
            .collect::<Result<Vec<_>>>()?;
        // The block reads only the keys and tensors above.
        let arch = gguf_file::Value::String("zen6".into());
        let md = metadata(EOS, HEADS, &MULT, &OFFSET, &SIZE);
        let mut kv: Vec<(&str, &gguf_file::Value)> = vec![("general.architecture", &arch)];
        kv.extend(md.iter().map(|(k, v)| (k.as_str(), v)));
        let named: Vec<(&str, &QTensor)> = quantized.iter().map(|(n, t)| (n.as_str(), t)).collect();
        let mut file = Cursor::new(Vec::new());
        gguf_file::write(&mut file, &kv, &named)?;

        let mut file = Cursor::new(file.into_inner());
        let mut readers = [&mut file];
        let mut ct = Content::from_readers(&mut readers)?;
        let hash = Hash::from_gguf(&ContentMetadata {
            path_prefix: "zen6",
            metadata: ct.get_metadata(),
        })?;
        Ok((Ngram::load(&mut ct, hash, 1, EPS, &dev)?, weights))
    }

    fn fresh(ngram: &Ngram, batch: usize) -> Result<GdnLayerCache> {
        let (c, rows) = ngram.history()?;
        Ok(GdnLayerCache {
            conv_state: Tensor::zeros((batch, c, rows), DType::F32, &Device::Cpu)?,
            recurrent_state: Tensor::zeros(batch, DType::F32, &Device::Cpu)?,
            seqlen_offset: 0,
            trail: None,
        })
    }

    /// Streams (batch, seq, STREAMS, HIDDEN) and embeddings (batch, seq, WIDTH).
    fn inputs(seed: u64, batch: usize, seq: usize) -> Result<(Tensor, Tensor)> {
        let mut rng = StdRng::seed_from_u64(seed);
        let x = uniform(&mut rng, batch * seq * STREAMS * HIDDEN, -2.0, 2.0);
        let e = uniform(&mut rng, batch * seq * WIDTH, -1.0, 1.0);
        Ok((
            Tensor::from_vec(x, (batch, seq, STREAMS, HIDDEN), &Device::Cpu)?,
            Tensor::from_vec(e, (batch, seq, WIDTH), &Device::Cpu)?,
        ))
    }

    /// max |got - want| / max |want|
    fn gap(got: &Tensor, want: &[f64]) -> Result<f64> {
        let got = got.flatten_all()?.to_vec1::<f32>()?;
        assert_eq!(got.len(), want.len());
        let scale = want.iter().fold(0f64, |m, w| m.max(w.abs()));
        let worst = got
            .iter()
            .zip(want)
            .fold(0f64, |m, (g, w)| m.max((f64::from(*g) - w).abs()));
        Ok(worst / scale)
    }

    /// The block matches its f64 reference, delta and the history it leaves.
    #[test]
    fn block_matches_reference() -> Result<()> {
        let (ngram, weights) = fixture(1)?;
        let (batch, seq) = (2, 13);
        let (x, e) = inputs(2, batch, seq)?;
        let mut cache = fresh(&ngram, batch)?;
        let delta = ngram.forward(&x, &e, &mut cache)?;
        assert_eq!(delta.dims(), &[batch, seq, STREAMS, HIDDEN]);
        assert_eq!(cache.seqlen_offset, seq);
        for i in 0..batch {
            let xi = wide(&x.i(i)?.flatten_all()?.to_vec1::<f32>()?);
            let ei = wide(&e.i(i)?.flatten_all()?.to_vec1::<f32>()?);
            let (want, history) = block(&weights, &xi, &ei, STREAMS, HIDDEN, WIDTH, 3, EPS);
            let d = gap(&delta.i(i)?, &want)?;
            assert!(d < 1e-5, "sequence {i}: delta off by {d:e}");
            // The cache holds (channels, rows); the reference lists rows of channels.
            let h = gap(&cache.conv_state.i(i)?.t()?, &history)?;
            assert!(h < 1e-5, "sequence {i}: history off by {h:e}");
        }
        Ok(())
    }

    /// Chunks carried through the cache, one of them a single decode token, give the one-pass delta.
    #[test]
    fn block_chunked_matches_whole() -> Result<()> {
        let (ngram, _) = fixture(3)?;
        let (batch, seq) = (2, 13);
        let (x, e) = inputs(4, batch, seq)?;
        let mut cache = fresh(&ngram, batch)?;
        let whole = ngram.forward(&x, &e, &mut cache)?;
        let mut chunked = fresh(&ngram, batch)?;
        let mut parts = Vec::new();
        let mut at = 0;
        for len in [5, 1, 7] {
            parts.push(ngram.forward(
                &x.narrow(1, at, len)?,
                &e.narrow(1, at, len)?,
                &mut chunked,
            )?);
            at += len;
        }
        let want = wide(&whole.flatten_all()?.to_vec1::<f32>()?);
        let d = gap(&Tensor::cat(&parts, 1)?, &want)?;
        assert!(d < 1e-5, "chunked delta off by {d:e}");
        let state = wide(&cache.conv_state.flatten_all()?.to_vec1::<f32>()?);
        let h = gap(&chunked.conv_state, &state)?;
        assert!(h < 1e-5, "chunked history off by {h:e}");
        Ok(())
    }

    /// A continuing forward that keeps a trail notes, after each position, the history a forward
    /// stopping there would leave, which is what a rewind restores.
    #[test]
    fn block_trail_is_the_history_after_each_position() -> Result<()> {
        let (ngram, _) = fixture(5)?;
        let (batch, head, tail) = (2, 5, 8);
        let (x, e) = inputs(6, batch, head + tail)?;
        let mut cache = fresh(&ngram, batch)?;
        ngram.forward(&x.narrow(1, 0, head)?, &e.narrow(1, 0, head)?, &mut cache)?;
        cache.trail = Some(GdnTrail::default());
        ngram.forward(
            &x.narrow(1, head, tail)?,
            &e.narrow(1, head, tail)?,
            &mut cache,
        )?;
        let trail = cache
            .trail
            .expect("the forward keeps the trail it was asked for");
        assert_eq!(trail.conv.len(), tail);
        for (t, noted) in trail.conv.iter().enumerate() {
            let mut stop = fresh(&ngram, batch)?;
            let len = head + t + 1;
            ngram.forward(&x.narrow(1, 0, len)?, &e.narrow(1, 0, len)?, &mut stop)?;
            let want = wide(&stop.conv_state.flatten_all()?.to_vec1::<f32>()?);
            let h = gap(noted, &want)?;
            assert!(h < 1e-5, "trail after position {t} off by {h:e}");
        }
        Ok(())
    }

    /// A cache with one attention layer and the block's side pool after it.
    fn side_cache(ngram: &Ngram) -> Result<HybridCache> {
        let cfg = HybridCacheConfig {
            layer_types: vec![HybridLayerType::Attention],
            max_seq_len: 64,
            pools: vec![ngram.pool(DType::F32)?],
            side_kv: 0,
            lazy_recurrent_from: None,
        };
        HybridCache::new(cfg, &Device::Cpu)
    }

    /// One forward of the block through the side pool, as the model runs it.
    fn pooled(
        ngram: &Ngram,
        cache: &mut HybridCache,
        slot: usize,
        (x, e): (&Tensor, &Tensor),
        trail: bool,
    ) -> Result<Tensor> {
        let side = cache.num_layers();
        let pool = cache
            .get_mut(side)
            .and_then(HybridLayerCache::as_recurrent_pool_mut)
            .expect("the side pool");
        let offset = pool.get_seqlen_offset(slot);
        forward_pooled(pool, PoolSlots::One { slot, offset }, side, trail, |c| {
            ngram.forward(x, e, c)
        })
    }

    /// In its side pool the block rewinds and restores like a GDN layer. A verify keeps the conv
    /// trail; rewinding the rejected drafts and decoding on gives what decoding the accepted
    /// tokens one at a time gives, and so does a snapshot of the prompt restored into another slot.
    #[test]
    fn block_rewinds_and_restores_in_a_side_pool() -> Result<()> {
        const VERIFY: usize = 4;
        let (prompt, kept) = (6, 2);
        let (ngram, _) = fixture(9)?;
        let (x, e) = inputs(10, 1, prompt + VERIFY)?;
        let (wrong_x, wrong_e) = inputs(11, 1, VERIFY - kept)?;
        let at = |t: usize, len: usize| -> Result<(Tensor, Tensor)> {
            Ok((x.narrow(1, t, len)?, e.narrow(1, t, len)?))
        };
        let (px, pe) = at(0, prompt)?;

        let mut plain = side_cache(&ngram)?;
        let slot = plain.allocate_seq().expect("a slot");
        pooled(&ngram, &mut plain, slot, (&px, &pe), false)?;
        let mut want = Vec::with_capacity(VERIFY);
        for t in prompt..prompt + VERIFY {
            let (xt, et) = at(t, 1)?;
            let d = pooled(&ngram, &mut plain, slot, (&xt, &et), false)?;
            want.push(wide(&d.flatten_all()?.to_vec1::<f32>()?));
        }

        let mut spec = side_cache(&ngram)?;
        let slot = spec.allocate_seq().expect("a slot");
        pooled(&ngram, &mut spec, slot, (&px, &pe), false)?;
        let snapshot = spec.snapshot_recurrent_state(slot)?;
        let (ax, ae) = at(prompt, kept)?;
        let vx = Tensor::cat(&[&ax, &wrong_x], 1)?;
        let ve = Tensor::cat(&[&ae, &wrong_e], 1)?;
        let verified = pooled(&ngram, &mut spec, slot, (&vx, &ve), true)?;
        for (t, want) in want.iter().enumerate().take(kept) {
            let d = gap(&verified.narrow(1, t, 1)?, want)?;
            assert!(d < 1e-5, "accepted draft {t} off by {d:e}");
        }
        spec.rewind_recurrent(slot, VERIFY - kept)?;
        assert_eq!(spec.recurrent_offset(slot), Some(prompt + kept));
        for (t, want) in want.iter().enumerate().skip(kept) {
            let (xt, et) = at(prompt + t, 1)?;
            let d = gap(&pooled(&ngram, &mut spec, slot, (&xt, &et), false)?, want)?;
            assert!(d < 1e-5, "token {t} after the rewind off by {d:e}");
        }

        let other = spec.allocate_seq().expect("a second slot");
        spec.restore_recurrent_state(other, &snapshot)?;
        assert_eq!(spec.recurrent_offset(other), Some(prompt));
        for (t, want) in want.iter().enumerate() {
            let (xt, et) = at(prompt + t, 1)?;
            let d = gap(&pooled(&ngram, &mut spec, other, (&xt, &et), false)?, want)?;
            assert!(d < 1e-5, "token {t} after the restore off by {d:e}");
        }
        Ok(())
    }

    /// The embedding of a chunk is its hashed rows of the table, laid end to end.
    #[test]
    fn embed_gathers_hashed_rows() -> Result<()> {
        let (ngram, _) = fixture(7)?;
        let prior = vec![vec![5, 1], vec![]];
        let ids = vec![vec![2, 9, 4], vec![7, 7, 3]];
        let e = ngram.embed(&prior, &ids, &Device::Cpu)?;
        assert_eq!(e.dims(), &[2, 3, WIDTH]);
        let Table::Gguf(table) = &ngram.table else {
            panic!("a GGUF table")
        };
        let table = table.dequantize(&Device::Cpu)?;
        for (i, (p, c)) in prior.iter().zip(&ids).enumerate() {
            let rows = Tensor::new(ngram.hash.rows(p, c), &Device::Cpu)?;
            let want = table.index_select(&rows, 0)?.reshape((3, WIDTH))?;
            let want = wide(&want.flatten_all()?.to_vec1::<f32>()?);
            assert_eq!(gap(&e.i(i)?, &want)?, 0.0, "sequence {i}");
        }
        Ok(())
    }

    /// A table whose data starts 2 bytes into the data section (an odd 2-byte offset): rows come
    /// back byte-exact, and the device dequant is f32(fp8) · f32(scale) rounded once.
    #[test]
    fn fp8_table_reads_unaligned_rows() -> Result<()> {
        let (rows, width, shards) = (5usize, 6usize, 3usize);
        let bytes: Vec<u8> = (0..rows * width * shards)
            .map(|i| (i * 37 % 251) as u8 & 0x7e)
            .collect();
        let mut header = serde_json::Map::new();
        // a 2-byte BF16 scale first, so the shards start at data offset 2
        header.insert(
            "t.weight_scale".into(),
            serde_json::json!({"dtype": "BF16", "shape": [1], "data_offsets": [0, 2]}),
        );
        for sh in 0..shards {
            let start = 2 + sh * rows * width;
            header.insert(
                format!("t.shard_{sh}.weight"),
                serde_json::json!({"dtype": "F8_E4M3", "shape": [rows, width], "data_offsets": [start, start + rows * width]}),
            );
        }
        let mut json = serde_json::to_vec(&header).map_err(hanzo_ml::Error::wrap)?;
        // an odd header length puts the data section itself off 8-byte alignment too
        while (8 + json.len()) % 2 == 0 {
            json.push(b' ');
        }
        let scale = half::bf16::from_f32(0.0123);
        let mut file = (json.len() as u64).to_le_bytes().to_vec();
        file.extend(&json);
        file.extend(scale.to_le_bytes());
        file.extend(&bytes);
        let path = std::env::temp_dir().join(format!(
            "hanzo-ple-table-{}.safetensors",
            std::process::id()
        ));
        std::fs::write(&path, &file).map_err(hanzo_ml::Error::wrap)?;
        let table = Fp8Table::open(&[path], "t")?;
        let picks = [0u32, 4, 5, 9, 14, 7];
        let got = table.bytes(&picks)?;
        for (i, &r) in picks.iter().enumerate() {
            let at = r as usize * width;
            assert_eq!(
                &got[i * width..(i + 1) * width],
                &bytes[at..at + width],
                "row {r}"
            );
        }
        assert_eq!(table.scale, scale.to_f32());
        let e = Tensor::from_raw_buffer(&got, DType::F8E4M3, &[picks.len(), width], &Device::Cpu)?
            .to_dtype(DType::F32)?
            .affine(f64::from(table.scale), 0.0)?
            .to_dtype(DType::BF16)?
            .to_dtype(DType::F32)?
            .flatten_all()?
            .to_vec1::<f32>()?;
        for (i, b) in got.iter().enumerate() {
            let want =
                half::bf16::from_f32(float8::F8E4M3::from_bits(*b).to_f32() * scale.to_f32())
                    .to_f32();
            assert_eq!(e[i].to_bits(), want.to_bits(), "element {i}");
        }
        Ok(())
    }

    #[cfg(feature = "cuda")]
    #[test]
    fn block_cuda_canonical_dsl_matches_cpu_and_trail() -> Result<()> {
        let Ok(cuda_dev) = Device::new_cuda(0) else {
            return Ok(());
        };
        let (ngram_cpu, weights) = fixture(17)?;
        let (batch, head, tail) = (2, 5, 6);
        let (x_cpu, e_cpu) = inputs(18, batch, head + tail)?;

        // Build identical Ngram on CUDA from the same weights.
        let quant = |t: &Tensor| -> Result<Arc<dyn QuantMethod>> {
            gguf_qmm(QTensor::quantize(&t.to_device(&cuda_dev)?, GgmlDType::F32)?)
        };
        let key_t = Tensor::from_vec(
            weights.key.iter().map(|&v| v as f32).collect(),
            (STREAMS * HIDDEN, WIDTH),
            &Device::Cpu,
        )?;
        let val_t = Tensor::from_vec(
            weights.value.iter().map(|&v| v as f32).collect(),
            (HIDDEN, WIDTH),
            &Device::Cpu,
        )?;
        let ngram_gpu = Ngram {
            hash: Hash {
                eos: ngram_cpu.hash.eos,
                heads: ngram_cpu.hash.heads,
                mult: ngram_cpu.hash.mult.clone(),
                offset: ngram_cpu.hash.offset.clone(),
                size: ngram_cpu.hash.size.clone(),
            },
            table: Table::Gguf(Arc::new(QTensor::quantize(
                &Tensor::zeros((1, 4), DType::F32, &Device::Cpu)?,
                GgmlDType::F32,
            )?)),
            key: quant(&key_t)?,
            value: quant(&val_t)?,
            norm_query: ngram_cpu.norm_query.to_device(&cuda_dev)?,
            norm_key: ngram_cpu.norm_key.to_device(&cuda_dev)?,
            norm_conv: ngram_cpu.norm_conv.to_device(&cuda_dev)?,
            conv: ngram_cpu.conv.to_device(&cuda_dev)?,
            eps: EPS,
            overlay: Arc::new(crate::memory::SparseMemoryOverlay::new()),
        };

        let (c, rows) = ngram_gpu.history()?;
        let mut cache_cpu = fresh(&ngram_cpu, batch)?;
        let mut cache_gpu = GdnLayerCache {
            conv_state: Tensor::zeros((batch, c, rows), DType::F32, &cuda_dev)?,
            recurrent_state: Tensor::zeros(batch, DType::F32, &cuda_dev)?,
            seqlen_offset: 0,
            trail: None,
        };

        let x_gpu = x_cpu.to_device(&cuda_dev)?;
        let e_gpu = e_cpu.to_device(&cuda_dev)?;

        // Head chunk
        let d_cpu_0 = ngram_cpu.forward(
            &x_cpu.narrow(1, 0, head)?,
            &e_cpu.narrow(1, 0, head)?,
            &mut cache_cpu,
        )?;
        let d_gpu_0 = ngram_gpu.forward(
            &x_gpu.narrow(1, 0, head)?,
            &e_gpu.narrow(1, 0, head)?,
            &mut cache_gpu,
        )?;
        let want0 = wide(&d_cpu_0.flatten_all()?.to_vec1::<f32>()?);
        let g0 = gap(&d_gpu_0.to_device(&Device::Cpu)?, &want0)?;
        assert!(g0 < 2e-5, "CUDA PLE head delta off by {g0:e}");

        // Tail chunk with speculative conv-trail recording
        cache_cpu.trail = Some(GdnTrail::default());
        cache_gpu.trail = Some(GdnTrail::default());
        let d_cpu_1 = ngram_cpu.forward(
            &x_cpu.narrow(1, head, tail)?,
            &e_cpu.narrow(1, head, tail)?,
            &mut cache_cpu,
        )?;
        let d_gpu_1 = ngram_gpu.forward(
            &x_gpu.narrow(1, head, tail)?,
            &e_gpu.narrow(1, head, tail)?,
            &mut cache_gpu,
        )?;
        let want1 = wide(&d_cpu_1.flatten_all()?.to_vec1::<f32>()?);
        let g1 = gap(&d_gpu_1.to_device(&Device::Cpu)?, &want1)?;
        assert!(g1 < 2e-5, "CUDA PLE tail delta off by {g1:e}");

        let st_want = wide(&cache_cpu.conv_state.flatten_all()?.to_vec1::<f32>()?);
        let gs = gap(&cache_gpu.conv_state.to_device(&Device::Cpu)?, &st_want)?;
        assert!(gs < 2e-5, "CUDA PLE final conv_state off by {gs:e}");

        let tr_cpu = cache_cpu.trail.expect("cpu trail").conv;
        let tr_gpu = cache_gpu.trail.expect("gpu trail").conv;
        assert_eq!(tr_cpu.len(), tr_gpu.len());
        for (t, (wc, wg)) in tr_cpu.iter().zip(tr_gpu.iter()).enumerate() {
            let tw = wide(&wc.flatten_all()?.to_vec1::<f32>()?);
            let gt = gap(&wg.to_device(&Device::Cpu)?, &tw)?;
            assert!(gt < 2e-5, "CUDA PLE conv trail step {t} off by {gt:e}");
        }
        Ok(())
    }

    #[test]
    fn fp8_table_open_shared_deduplicates_single_and_multi_shard_layouts() -> Result<()> {
        let dir = std::env::temp_dir().join(format!("hanzo-ple-shared-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir)?;

        let s0 = Tensor::from_vec(
            vec![0.5f32, -1.0, 1.5, 2.0, -0.5, 0.0, 1.0, -2.0],
            (4, 2),
            &Device::Cpu,
        )?
        .to_dtype(DType::F8E4M3)?;
        let s1 = Tensor::from_vec(
            vec![1.0f32, 0.5, -1.5, 0.0, 2.0, -1.0, 0.5, 1.5],
            (4, 2),
            &Device::Cpu,
        )?
        .to_dtype(DType::F8E4M3)?;
        let sc = Tensor::new(0.125f32, &Device::Cpu)?.to_dtype(DType::BF16)?;

        // Layout A: single merged file holding both shards + scale
        let merged = dir.join("merged.safetensors");
        hanzo_ml::safetensors::save(
            &std::collections::HashMap::from([
                ("t.shard_0.weight".to_string(), s0.clone()),
                ("t.shard_1.weight".to_string(), s1.clone()),
                ("t.weight_scale".to_string(), sc.clone()),
            ]),
            &merged,
        )?;

        // Layout B: 3 separate files (shard_0, shard_1, and scale in file 3 — like zen7-coder/cyber)
        let f0 = dir.join("split-0.safetensors");
        let f1 = dir.join("split-1.safetensors");
        let f2 = dir.join("split-scale.safetensors");
        hanzo_ml::safetensors::save(
            &std::collections::HashMap::from([("t.shard_0.weight".to_string(), s0)]),
            &f0,
        )?;
        hanzo_ml::safetensors::save(
            &std::collections::HashMap::from([("t.shard_1.weight".to_string(), s1)]),
            &f1,
        )?;
        hanzo_ml::safetensors::save(
            &std::collections::HashMap::from([("t.weight_scale".to_string(), sc)]),
            &f2,
        )?;

        let t_merged = Fp8Table::open_shared(&[merged], "t")?;
        let t_split = Fp8Table::open_shared(&[f0, f1, f2], "t")?;
        assert!(
            Arc::ptr_eq(&t_merged, &t_split),
            "identical FP8 PLE tables must share one Arc<Fp8Table> even across 1-file vs multi-file layouts"
        );
        let _ = std::fs::remove_dir_all(&dir);
        Ok(())
    }

    #[test]
    fn mode_serving_session_routes_isolates_overrides_and_unmounts_exact() -> Result<()> {
        use crate::kv_cache::CacheProvenance;
        use crate::legacy::THREE_GRAM_ROW_START;
        use hanzo_ml::ple_ngram::{ModeMemoryBank, ModeNamespace};

        let (ngram, _) = fixture(23)?;
        let prior = vec![vec![5, 1]];
        let ids = vec![vec![2, 9, 4]];
        let hashed_rows = ngram.hash.rows(&prior[0], &ids[0]);
        let two_gram_row = hashed_rows[0];
        let target_row_a = hashed_rows[2];
        let target_row_b = hashed_rows[3];
        assert_ne!(target_row_a, target_row_b);
        assert_ne!(two_gram_row, target_row_a);

        // Strict 3-gram protection + INT4 group-64 bank storage
        let mut strict_bank =
            ModeMemoryBank::new("strict_3gram", ModeNamespace::Public, 16, DType::F32, true)?;
        assert!(strict_bank.write(&[(42, vec![1.0; 16])]).is_err());
        let r_int4 = strict_bank.write_int4(&[(THREE_GRAM_ROW_START + 7, vec![2.5; 16])], 8)?;
        assert_eq!(r_int4, 1);
        assert!(strict_bank.memory_bytes() < 16 * 2);

        let mut devices = vec![Device::Cpu];
        #[cfg(feature = "cuda")]
        if let Ok(cuda_dev) = Device::new_cuda(0) {
            devices.push(cuda_dev);
        }

        for dev in devices {
            let base_prov = CacheProvenance::new(Some("tenant-a"), "zen7-35b-a3b", None);
            let base_vec = ngram
                .embed(&prior, &ids, &dev)?
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;

            let mut session = ModeServingSession::new(ROW, DType::F32, &dev);
            let mut hanzo =
                ModeMemoryBank::new("hanzo", ModeNamespace::Public, ROW, DType::F32, false)?;
            hanzo.write(&[(target_row_a, vec![3.25; ROW])])?;
            let mut coder =
                ModeMemoryBank::new("coder", ModeNamespace::Public, ROW, DType::F32, false)?;
            coder.write(&[(target_row_a, vec![5.25; ROW])])?;
            let mut priv_bank = ModeMemoryBank::new(
                "private_hanzo_inc",
                ModeNamespace::Private("hanzo-inc".into()),
                ROW,
                DType::F32,
                false,
            )?;
            priv_bank.write(&[(target_row_b, vec![-6.5; ROW])])?;

            session.registry_mut().load(hanzo)?;
            session.registry_mut().load(coder)?;
            session.registry_mut().load(priv_bank)?;

            assert!(session
                .compose_banks(&["private_hanzo_inc".into()], &[], &base_prov)
                .is_err());

            let (prov_pub, rep_pub) = session.bind_request("zen7-coder", &[], &base_prov)?;
            assert_eq!(rep_pub.overlay_revision, 1);
            assert_eq!(prov_pub.overlay_rev, Some(1));
            assert_eq!(rep_pub.cross_bank_collisions, 1);
            assert_ne!(prov_pub.isolation_digest(), base_prov.isolation_digest());

            let pub_embed = ngram
                .embed_with_overlay(&prior, &ids, session.snapshot(), &dev)?
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            assert_eq!(&pub_embed[0..ROW], &base_vec[0..ROW]);
            assert!(pub_embed[2 * ROW..3 * ROW]
                .iter()
                .all(|&v| (v - 4.25).abs() < 1e-5));
            assert_eq!(&pub_embed[3 * ROW..4 * ROW], &base_vec[3 * ROW..4 * ROW]);

            let (prov_priv, rep_priv) =
                session.bind_request("zen7-coder", &["hanzo-inc"], &base_prov)?;
            assert_eq!(rep_priv.overlay_revision, 2);
            assert_eq!(prov_priv.overlay_rev, Some(2));
            assert_ne!(prov_priv.isolation_digest(), prov_pub.isolation_digest());

            let priv_embed = ngram
                .embed_with_overlay(&prior, &ids, session.snapshot(), &dev)?
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            assert!(priv_embed[3 * ROW..4 * ROW]
                .iter()
                .all(|&v| (v - (-6.5)).abs() < 1e-5));

            session.registry_mut().rollback_bank("coder", 0)?;
            let (prov_rb, rep_rb) = session.bind_request("zen7-coder", &[], &base_prov)?;
            assert_eq!(rep_rb.overlay_revision, 3);
            assert_ne!(prov_rb.isolation_digest(), prov_pub.isolation_digest());
            let rb_embed = ngram
                .embed_with_overlay(&prior, &ids, session.snapshot(), &dev)?
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            assert!(rb_embed[2 * ROW..3 * ROW]
                .iter()
                .all(|&v| (v - 3.25).abs() < 1e-5));

            let restored_prov = session.unmount(&base_prov);
            assert_eq!(restored_prov.overlay_rev, None);
            assert_eq!(
                restored_prov.isolation_digest(),
                base_prov.isolation_digest()
            );
            let unmounted_embed = ngram
                .embed_with_overlay(&prior, &ids, session.snapshot(), &dev)?
                .to_device(&Device::Cpu)?
                .flatten_all()?
                .to_vec1::<f32>()?;
            assert_eq!(unmounted_embed, base_vec);
        }
        Ok(())
    }

    #[test]
    fn ple_mmap_demand_paged_random_advisory_is_default_and_non_fatal() -> Result<()> {
        // Default must be demand-paged MADV_RANDOM only (no eager MADV_WILLNEED prefetch).
        let dir = tempfile::tempdir().map_err(hanzo_ml::Error::wrap)?;
        let path = dir.path().join("ple_test.bin");
        std::fs::write(&path, vec![0x3Cu8; 32 * 1024]).map_err(hanzo_ml::Error::wrap)?;
        let f = std::fs::File::open(&path).map_err(hanzo_ml::Error::wrap)?;
        let map = unsafe { memmap2::Mmap::map(&f).map_err(hanzo_ml::Error::wrap)? };
        // Unaligned start/end exercises OS page-size alignment + MADV_RANDOM demand paging.
        advise_ple_mmap_resident(&map, 123, 24_576, "test.ple");
        assert_eq!(map[123], 0x3C);
        assert_eq!(map[24_575], 0x3C);
        Ok(())
    }

    #[test]
    fn gguf_ple_table_resolves_mmap_range_for_madv_random() -> Result<()> {
        use hanzo_ml::quantized::gguf_file::{write as write_gguf, Value};
        let dir = tempfile::tempdir().map_err(hanzo_ml::Error::wrap)?;
        let path = dir.path().join("ple_table.gguf");
        let rows = 8usize;
        let width = 32usize;
        let data: Vec<f32> = (0..rows * width).map(|i| i as f32 * 0.25).collect();
        let qt = QTensor::quantize(
            &Tensor::from_vec(data, (rows, width), &Device::Cpu)?,
            hanzo_ml::quantized::GgmlDType::Q8_0,
        )?;
        {
            let mut f = std::fs::File::create(&path).map_err(hanzo_ml::Error::wrap)?;
            let arch = Value::String("qwen35moe".into());
            let meta = [("general.architecture", &arch)];
            let tensors = [("per_layer_token_embd.weight", &qt)];
            write_gguf(&mut f, &meta, &tensors)?;
        }
        let mut f = std::fs::File::open(&path).map_err(hanzo_ml::Error::wrap)?;
        let map = Arc::new(unsafe { memmap2::Mmap::map(&f).map_err(hanzo_ml::Error::wrap)? });
        let mut readers: [&mut std::fs::File; 1] = [&mut f];
        let mut ct = Content::from_readers_with_mmaps(&mut readers, vec![map])?;
        let (mmap, start, end) = ct
            .tensor_mmap_range("per_layer_token_embd.weight")
            .expect("mmap-backed GGUF PLE table must expose its byte extent");
        assert_eq!(end - start, qt.storage_size_in_bytes());
        advise_ple_mmap_resident(&mmap, start, end, "per_layer_token_embd.weight");
        let loaded = ct.tensor_shared("per_layer_token_embd.weight", &Device::Cpu)?;
        assert_eq!(loaded.shape().dims(), &[rows, width]);
        Ok(())
    }

    #[test]
    fn fp8_table_bytes_parallel_matches_serial() -> Result<()> {
        let dir = tempfile::tempdir().map_err(hanzo_ml::Error::wrap)?;
        let width = 16usize;
        let rows_per_shard = 512usize;
        let num_shards = 3usize;
        let mut shards = Vec::with_capacity(num_shards);
        for s in 0..num_shards {
            let path = dir.path().join(format!("shard_{s}.bin"));
            let mut data = vec![0u8; 64 + rows_per_shard * width];
            for r in 0..rows_per_shard {
                for b in 0..width {
                    data[64 + r * width + b] = ((s * 97 + r * 13 + b * 7) & 0xFF) as u8;
                }
            }
            std::fs::write(&path, &data).map_err(hanzo_ml::Error::wrap)?;
            let f = std::fs::File::open(&path).map_err(hanzo_ml::Error::wrap)?;
            let map = Arc::new(unsafe { memmap2::Mmap::map(&f).map_err(hanzo_ml::Error::wrap)? });
            shards.push((map, 64usize));
        }
        let table = Fp8Table {
            shards,
            rows_per_shard,
            width,
            scale: 1.0,
        };
        let total_rows = rows_per_shard * num_shards;
        // 2048 >= 1024 exercises the Rayon parallel gather path.
        let query: Vec<u32> = (0..2048usize)
            .map(|i| ((i * 251 + 17) % total_rows) as u32)
            .collect();
        let parallel = table.bytes(&query)?;
        assert_eq!(parallel.len(), query.len() * width);
        for (idx, &r) in query.iter().enumerate() {
            let single = table.bytes(&[r])?;
            assert_eq!(&parallel[idx * width..(idx + 1) * width], single.as_slice());
        }
        assert!(table.bytes(&[total_rows as u32]).is_err());
        Ok(())
    }

    #[test]
    fn fp8_table_open_resolves_duplicate_weight_scale_via_index_owner() -> Result<()> {
        use safetensors::tensor::{Dtype, TensorView};
        let dir = tempfile::tempdir().map_err(hanzo_ml::Error::wrap)?;
        let prefix = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding";
        let shard0_name = format!("{prefix}.shard_0.weight");
        let scale_name = format!("{prefix}.weight_scale");

        let s1 = dir.path().join("model-00001-of-00011.safetensors");
        let s6 = dir.path().join("model-00006-of-00011.safetensors");

        let table_bytes = vec![0x38u8; 4 * 8];
        let scale_owner_bytes = 0.25f32.to_le_bytes().to_vec();
        let scale_dup_bytes = 0.75f32.to_le_bytes().to_vec();
        let dense_bytes = 1.0f32.to_le_bytes().to_vec();

        let s1_data = safetensors::serialize(
            [
                (
                    shard0_name.as_str(),
                    TensorView::new(Dtype::F8_E4M3, vec![4, 8], &table_bytes).unwrap(),
                ),
                (
                    scale_name.as_str(),
                    TensorView::new(Dtype::F32, vec![1], &scale_owner_bytes).unwrap(),
                ),
            ],
            None,
        )
        .unwrap();
        std::fs::write(&s1, s1_data).map_err(hanzo_ml::Error::wrap)?;

        let s6_data = safetensors::serialize(
            [
                (
                    scale_name.as_str(),
                    TensorView::new(Dtype::F32, vec![1], &scale_dup_bytes).unwrap(),
                ),
                (
                    "dense.weight",
                    TensorView::new(Dtype::F32, vec![1], &dense_bytes).unwrap(),
                ),
            ],
            None,
        )
        .unwrap();
        std::fs::write(&s6, s6_data).map_err(hanzo_ml::Error::wrap)?;

        let idx = serde_json::json!({
            "metadata": { "total_size": 40 },
            "weight_map": {
                shard0_name: "model-00001-of-00011.safetensors",
                scale_name: "model-00001-of-00011.safetensors",
                "dense.weight": "model-00006-of-00011.safetensors",
            }
        });
        std::fs::write(
            dir.path().join("model.safetensors.index.json"),
            serde_json::to_vec(&idx).unwrap(),
        )
        .map_err(hanzo_ml::Error::wrap)?;

        for order in [vec![s1.clone(), s6.clone()], vec![s6.clone(), s1.clone()]] {
            let table = Fp8Table::open(&order, prefix)?;
            assert!(
                (table.scale - 0.25).abs() < 1e-6,
                "expected owner scale 0.25, got {}",
                table.scale
            );
        }
        Ok(())
    }
}

#[cfg(test)]
mod ple_prefetch_unit_tests {
    use super::merge_ple_page_ranges;

    #[test]
    fn merge_ple_page_ranges_coalesces_adjacent_and_unsorted_rows() {
        // 4 KiB pages, base=0, row_bytes=128 (32 rows/page).
        // Rows 50 (page 1), 0 (page 0), 31 (page 0), 32 (page 1), 200 (page 6).
        let merged = merge_ple_page_ranges(0, 128, &[50, 0, 31, 32, 200], 4096, 1024 * 1024);
        assert_eq!(merged, vec![(0, 8192), (24576, 28672)]);
    }
}
