//! zprov: read-only provenance hashing and tensor diffing.
//!
//!   zprov scan  <out_dir> <model_dir>...   per-file sha256 + per-tensor sha256 sidecars
//!   zprov stream <out_dir> <size> <name>   hash one safetensors stream from stdin
//!   zprov diff  <out_dir> <a.files.json> <b.files.json>   tensor-level diff summary (JSON on stdout)
//!
//! `scan` writes <out_dir>/<name>.files.json per model dir and
//! <out_dir>/tensors/<file_sha256>.json per safetensors file. Hardlinked files
//! (same dev+inode) are hashed once. Files are streamed sequentially; nothing is written
//! next to the models and no GPU is touched.

use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::Read;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

type Res<T> = Result<T, String>;
/// name -> (tensor sha256, dtype+shape, shard file)
type TensorMap = BTreeMap<String, (String, String, String)>;

fn hex(d: &[u8]) -> String {
    d.iter().map(|b| format!("{b:02x}")).collect()
}

struct Tensor {
    name: String,
    dtype: String,
    shape: Value,
    start: u64,
    end: u64,
}

/// Parse a safetensors header from the front of `r`. Returns (consumed bytes, tensors or None when
/// the bytes are not a safetensors header; consumed bytes must still be hashed as file content).
fn read_header<R: Read>(r: &mut R, size: u64) -> Res<(Vec<u8>, Option<Vec<Tensor>>)> {
    let mut n = [0u8; 8];
    if size < 8 {
        let mut v = vec![0u8; size as usize];
        r.read_exact(&mut v).map_err(|e| e.to_string())?;
        return Ok((v, None));
    }
    r.read_exact(&mut n).map_err(|e| e.to_string())?;
    let hl = u64::from_le_bytes(n);
    if hl == 0 || hl > 100_000_000 || 8 + hl > size {
        return Ok((n.to_vec(), None));
    }
    let mut hb = vec![0u8; hl as usize];
    r.read_exact(&mut hb).map_err(|e| e.to_string())?;
    let mut full = n.to_vec();
    full.extend_from_slice(&hb);
    let v: Value = match serde_json::from_slice(&hb) {
        Ok(v) => v,
        Err(_) => return Ok((full, None)),
    };
    let obj = v.as_object().ok_or("header not object")?;
    let base = 8 + hl;
    let mut ts = Vec::new();
    for (k, t) in obj {
        if k == "__metadata__" {
            continue;
        }
        let o = t
            .get("data_offsets")
            .and_then(|x| x.as_array())
            .ok_or("no offsets")?;
        ts.push(Tensor {
            name: k.clone(),
            dtype: t["dtype"].as_str().unwrap_or("").to_string(),
            shape: t["shape"].clone(),
            start: base + o[0].as_u64().ok_or("off")?,
            end: base + o[1].as_u64().ok_or("off")?,
        });
    }
    ts.sort_by_key(|t| t.start);
    Ok((full, Some(ts)))
}

/// One sequential pass over `r`: file sha256 and, for safetensors, per-tensor sha256.
fn hash_reader<R: Read>(r: &mut R, size: u64, is_st: bool, out: &Path) -> Res<Value> {
    let mut fh = Sha256::new();
    let mut buf = vec![0u8; 8 << 20];
    let mut tensors: Option<Map<String, Value>> = None;
    let mut pos = 0u64;
    if is_st {
        let (hdr, ts) = read_header(r, size)?;
        fh.update(&hdr);
        pos = hdr.len() as u64;
        if let Some(ts) = ts {
            let mut m = Map::new();
            let irregular = ts.windows(2).any(|w| w[1].start < w[0].end)
                || ts
                    .iter()
                    .any(|t| t.start < pos || t.end < t.start || t.end > size);
            if irregular {
                // Shared or overlapping tensor storage: hash slices from memory (bounded).
                if size > (8u64 << 30) {
                    return Err("irregular tensor layout in a file over 8 GiB".into());
                }
                let mut rest = vec![0u8; (size - pos) as usize];
                r.read_exact(&mut rest).map_err(|e| e.to_string())?;
                fh.update(&rest);
                for t in &ts {
                    if t.end < t.start || t.end > size || t.start < pos {
                        return Err(format!("tensor {} outside file", t.name));
                    }
                    let b = &rest[(t.start - pos) as usize..(t.end - pos) as usize];
                    m.insert(
                        t.name.clone(),
                        json!({"dtype": t.dtype, "shape": t.shape, "bytes": t.end - t.start, "sha256": hex(&Sha256::digest(b))}),
                    );
                }
                tensors = Some(m);
                let sha = hex(&fh.finalize());
                return finish(sha, size, tensors, out);
            }
            for t in &ts {
                if t.start < pos || t.end < t.start || t.end > size {
                    return Err(format!("bad tensor layout at {}", t.name));
                }
                copy(r, &mut buf, t.start - pos, &mut fh, None)?;
                let mut th = Sha256::new();
                copy(r, &mut buf, t.end - t.start, &mut fh, Some(&mut th))?;
                pos = t.end;
                m.insert(
                    t.name.clone(),
                    json!({"dtype": t.dtype, "shape": t.shape, "bytes": t.end - t.start, "sha256": hex(&th.finalize())}),
                );
            }
            tensors = Some(m);
        }
    }
    copy(r, &mut buf, size - pos, &mut fh, None)?;
    let sha = hex(&fh.finalize());
    finish(sha, size, tensors, out)
}

fn finish(sha: String, size: u64, tensors: Option<Map<String, Value>>, out: &Path) -> Res<Value> {
    let mut e = json!({"sha256": sha, "size": size});
    if let Some(m) = tensors {
        e["tensors"] = json!(m.len());
        let tdir = out.join("tensors");
        fs::create_dir_all(&tdir).map_err(|e| e.to_string())?;
        fs::write(
            tdir.join(format!("{sha}.json")),
            serde_json::to_vec(&Value::Object(m)).unwrap(),
        )
        .map_err(|e| e.to_string())?;
    }
    Ok(e)
}

fn hash_file(path: &Path, out: &Path) -> Res<Value> {
    let mut f = File::open(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let size = f.metadata().map_err(|e| e.to_string())?.len();
    let is_st = path.extension().is_some_and(|e| e == "safetensors");
    hash_reader(&mut f, size, is_st, out).map_err(|e| format!("{}: {e}", path.display()))
}

fn copy<R: Read>(
    f: &mut R,
    buf: &mut [u8],
    mut n: u64,
    a: &mut Sha256,
    mut b: Option<&mut Sha256>,
) -> Res<()> {
    while n > 0 {
        let k = n.min(buf.len() as u64) as usize;
        f.read_exact(&mut buf[..k]).map_err(|e| e.to_string())?;
        a.update(&buf[..k]);
        if let Some(b) = b.as_mut() {
            b.update(&buf[..k]);
        }
        n -= k as u64;
    }
    Ok(())
}

fn walk(dir: &Path, rel: &Path, acc: &mut Vec<(PathBuf, PathBuf)>) -> Res<()> {
    let mut es: Vec<_> = fs::read_dir(dir)
        .map_err(|e| format!("{}: {e}", dir.display()))?
        .flatten()
        .collect();
    es.sort_by_key(|e| e.file_name());
    for e in es {
        let p = e.path();
        let r = rel.join(e.file_name());
        let md = fs::metadata(&p).map_err(|e| format!("{}: {e}", p.display()))?; // follows symlinks
        if md.is_dir() {
            walk(&p, &r, acc)?;
        } else {
            acc.push((p, r));
        }
    }
    Ok(())
}

fn scan(out: &Path, dirs: &[String]) -> Res<()> {
    fs::create_dir_all(out).map_err(|e| e.to_string())?;
    let cache: Arc<Mutex<HashMap<(u64, u64), Value>>> = Arc::new(Mutex::new(HashMap::new()));
    // Resume: entries from earlier runs, valid while size and mtime match.
    let cache_path = out.join("cache.jsonl");
    let mut prior: HashMap<(u64, u64), Value> = HashMap::new();
    if let Ok(txt) = fs::read_to_string(&cache_path) {
        for l in txt.lines() {
            if let Ok(v) = serde_json::from_str::<Value>(l) {
                if let (Some(d), Some(i)) = (v["dev"].as_u64(), v["ino"].as_u64()) {
                    prior.insert((d, i), v);
                }
            }
        }
    }
    let journal = Arc::new(Mutex::new(
        fs::OpenOptions::new()
            .create(true)
            .append(true)
            .open(&cache_path)
            .map_err(|e| e.to_string())?,
    ));
    let prior = Arc::new(prior);
    let mut jobs: Vec<(usize, PathBuf, PathBuf)> = Vec::new();
    for (i, d) in dirs.iter().enumerate() {
        let mut acc = Vec::new();
        walk(Path::new(d), Path::new(""), &mut acc)?;
        for (p, r) in acc {
            jobs.push((i, p, r));
        }
    }
    // Hash each unique inode once, biggest first for balance.
    let mut uniq: BTreeMap<(u64, u64), PathBuf> = BTreeMap::new();
    for (_, p, _) in &jobs {
        let md = fs::metadata(p).map_err(|e| e.to_string())?;
        uniq.entry((md.dev(), md.ino()))
            .or_insert_with(|| p.clone());
    }
    let mut work: Vec<((u64, u64), PathBuf)> = uniq.into_iter().collect();
    work.sort_by_key(|(_, p)| std::cmp::Reverse(fs::metadata(p).map(|m| m.len()).unwrap_or(0)));
    let work = Arc::new(Mutex::new(work));
    let nthreads: usize = std::env::var("ZPROV_THREADS")
        .ok()
        .and_then(|s| s.parse().ok())
        .unwrap_or(4);
    let errs = Arc::new(Mutex::new(Vec::<String>::new()));
    let mut hs = Vec::new();
    for _ in 0..nthreads {
        let (work, cache, errs, out) =
            (work.clone(), cache.clone(), errs.clone(), out.to_path_buf());
        let (journal, prior) = (journal.clone(), prior.clone());
        hs.push(std::thread::spawn(move || loop {
            let item = work.lock().unwrap().pop();
            let Some((k, p)) = item else { break };
            let md = match fs::metadata(&p) {
                Ok(m) => m,
                Err(e) => {
                    errs.lock().unwrap().push(e.to_string());
                    continue;
                }
            };
            if let Some(v) = prior.get(&k) {
                if v["size"].as_u64() == Some(md.len())
                    && v["mtime_ns"].as_i64() == Some(md.mtime() * 1_000_000_000 + md.mtime_nsec())
                {
                    cache.lock().unwrap().insert(k, v.clone());
                    continue;
                }
            }
            match hash_file(&p, &out) {
                Ok(mut v) => {
                    v["dev"] = json!(k.0);
                    v["ino"] = json!(k.1);
                    v["mtime_ns"] = json!(md.mtime() * 1_000_000_000 + md.mtime_nsec());
                    {
                        use std::io::Write;
                        let _ = writeln!(journal.lock().unwrap(), "{}", v);
                    }
                    eprintln!(
                        "hashed {} {}",
                        &v["sha256"].as_str().unwrap_or("")[..12],
                        p.display()
                    );
                    cache.lock().unwrap().insert(k, v);
                }
                Err(e) => errs.lock().unwrap().push(e),
            }
        }));
    }
    for h in hs {
        h.join().map_err(|_| "thread panic".to_string())?;
    }
    let errs = errs.lock().unwrap();
    if !errs.is_empty() {
        return Err(errs.join("\n"));
    }
    let cache = cache.lock().unwrap();
    for (i, d) in dirs.iter().enumerate() {
        let mut files = Vec::new();
        for (j, p, r) in &jobs {
            if *j != i {
                continue;
            }
            let md = fs::metadata(p).map_err(|e| e.to_string())?;
            let mut e = cache[&(md.dev(), md.ino())].clone();
            for k in ["dev", "ino", "mtime_ns"] {
                e.as_object_mut().unwrap().remove(k);
            }
            e["path"] = json!(r.to_string_lossy());
            e["hardlink_id"] = json!(format!("{}:{}", md.dev(), md.ino()));
            e["nlink"] = json!(md.nlink());
            if fs::symlink_metadata(p)
                .map(|m| m.file_type().is_symlink())
                .unwrap_or(false)
            {
                e["symlink"] = json!(true);
            }
            files.push(e);
        }
        files.sort_by(|a, b| a["path"].as_str().cmp(&b["path"].as_str()));
        let name = Path::new(d)
            .file_name()
            .unwrap()
            .to_string_lossy()
            .to_string();
        fs::write(
            out.join(format!("{name}.files.json")),
            serde_json::to_vec_pretty(&json!({"dir": d, "files": files})).unwrap(),
        )
        .map_err(|e| e.to_string())?;
    }
    Ok(())
}

/// Effective tensors of a model dir: when `model.safetensors.index.json` exists, a tensor is read
/// from the shard the index names (other copies are shadowed); otherwise the union of all shards.
/// Dir paths resolve against $ZPROV_ROOT (default "."). Returns (map, shadowed copies).
fn tensor_map(files_json: &Path, tdir: &Path) -> Res<(TensorMap, usize)> {
    let v: Value = serde_json::from_slice(&fs::read(files_json).map_err(|e| e.to_string())?)
        .map_err(|e| e.to_string())?;
    let root = PathBuf::from(std::env::var("ZPROV_ROOT").unwrap_or_else(|_| ".".into()));
    let dir = root.join(v["dir"].as_str().ok_or("dir")?);
    let index: Option<Value> = fs::read(dir.join("model.safetensors.index.json"))
        .ok()
        .and_then(|b| serde_json::from_slice(&b).ok());
    let mut all: BTreeMap<String, Vec<(String, String, String)>> = BTreeMap::new();
    for f in v["files"].as_array().ok_or("files")? {
        if f.get("tensors").is_none() {
            continue;
        }
        let sha = f["sha256"].as_str().unwrap();
        let t: Value = serde_json::from_slice(
            &fs::read(tdir.join(format!("{sha}.json"))).map_err(|e| format!("{sha}: {e}"))?,
        )
        .map_err(|e| e.to_string())?;
        for (k, x) in t.as_object().unwrap() {
            all.entry(k.clone()).or_default().push((
                x["sha256"].as_str().unwrap().to_string(),
                format!("{}{:?}", x["dtype"].as_str().unwrap(), x["shape"]),
                f["path"].as_str().unwrap().to_string(),
            ));
        }
    }
    let wm = index.as_ref().and_then(|i| i["weight_map"].as_object());
    let mut m = BTreeMap::new();
    let mut shadowed = 0;
    for (k, mut copies) in all {
        if copies.len() > 1 {
            shadowed += copies.len() - 1;
        }
        let pick = match wm.and_then(|w| w.get(&k)).and_then(|s| s.as_str()) {
            Some(shard) => copies.iter().position(|c| c.2 == shard),
            None if wm.is_some() => None, // not in the index: not loaded
            None => Some(0),
        };
        if let Some(i) = pick {
            m.insert(k, copies.swap_remove(i));
        }
    }
    Ok((m, shadowed))
}

/// Collapse indices so a diff stays readable: "layers.27.mlp.experts.12.up_proj.weight" becomes
/// "layers.*.mlp.experts.*.up_proj.weight" with the sorted layer list and the tensor count.
fn group(names: &[String]) -> Value {
    let mut g: BTreeMap<String, (std::collections::BTreeSet<u32>, u64)> = BTreeMap::new();
    for n in names {
        let parts: Vec<&str> = n.split('.').collect();
        let mut layer = None;
        let key: Vec<String> = parts
            .iter()
            .enumerate()
            .map(|(i, p)| {
                if i > 0 && parts[i - 1] == "layers" && p.parse::<u32>().is_ok() {
                    layer = p.parse::<u32>().ok();
                    "*".to_string()
                } else if i > 0 && matches!(parts[i - 1], "experts") && p.parse::<u32>().is_ok() {
                    "*".to_string()
                } else if let Some(r) = p.strip_prefix("shard_") {
                    if r.parse::<u32>().is_ok() {
                        "shard_*".to_string()
                    } else {
                        p.to_string()
                    }
                } else {
                    p.to_string()
                }
            })
            .collect();
        let e = g.entry(key.join(".")).or_default();
        if let Some(l) = layer {
            e.0.insert(l);
        }
        e.1 += 1;
    }
    let mut o = Map::new();
    for (k, (ls, n)) in g {
        o.insert(
            k,
            json!({"layers": ls.into_iter().collect::<Vec<_>>(), "tensors": n}),
        );
    }
    Value::Object(o)
}

fn class(n: &str) -> &'static str {
    if n.starts_with("mtp.") {
        "mtp"
    } else if n.starts_with("model.visual.") {
        "visual"
    } else if n.starts_with("zen7_loop") {
        "loop"
    } else if n.contains(".ple.") {
        "ple"
    } else if n.contains(".experts.") {
        "routed_experts"
    } else if n.contains("shared_expert") {
        "shared_expert"
    } else if n.contains(".self_attn.") {
        "self_attn"
    } else if n.contains(".linear_attn.") {
        "linear_attn"
    } else if n.contains("hyper_connection") {
        "hyper_connection"
    } else if n.contains(".mlp.gate.") {
        "router"
    } else if n.contains("embed_tokens") || n.starts_with("lm_head") {
        "embed_head"
    } else {
        "other"
    }
}

/// zprov agg <out_dir> <x.files.json>: per-class aggregate hashes over the effective tensors.
fn agg(out: &Path, f: &Path) -> Res<()> {
    let (m, shadowed) = tensor_map(f, &out.join("tensors"))?;
    let mut by: BTreeMap<&str, Sha256> = BTreeMap::new();
    let mut n: BTreeMap<&str, u64> = BTreeMap::new();
    for (k, (h, s, _)) in &m {
        by.entry(class(k))
            .or_default()
            .update(format!("{k}\t{h}\t{s}\n").as_bytes());
        *n.entry(class(k)).or_default() += 1;
    }
    let mut c = Map::new();
    for (k, h) in by {
        c.insert(
            k.to_string(),
            json!({"tensors": n[k], "sha256": hex(&h.finalize())}),
        );
    }
    println!(
        "{}",
        serde_json::to_string_pretty(
            &json!({"effective_tensors": m.len(), "shadowed_copies": shadowed, "classes": c})
        )
        .unwrap()
    );
    Ok(())
}

/// zprov rowdiff <fileA> <fileB> <tensor>...: rows that differ between two 2-D tensors (reads only those tensors).
fn rowdiff(a: &Path, b: &Path, names: &[String]) -> Res<()> {
    use std::io::{Seek, SeekFrom};
    let open = |p: &Path| -> Res<(File, Vec<Tensor>)> {
        let mut f = File::open(p).map_err(|e| format!("{}: {e}", p.display()))?;
        let size = f.metadata().map_err(|e| e.to_string())?.len();
        let (_, ts) = read_header(&mut f, size)?;
        Ok((f, ts.ok_or("not safetensors")?))
    };
    let (mut fa, ta) = open(a)?;
    let (mut fb, tb) = open(b)?;
    for n in names {
        let x = ta
            .iter()
            .find(|t| &t.name == n)
            .ok_or(format!("{n} not in A"))?;
        let y = tb
            .iter()
            .find(|t| &t.name == n)
            .ok_or(format!("{n} not in B"))?;
        let shape: Vec<u64> = x
            .shape
            .as_array()
            .ok_or("shape")?
            .iter()
            .map(|v| v.as_u64().unwrap_or(0))
            .collect();
        if x.end - x.start != y.end - y.start || shape.len() != 2 {
            return Err(format!("{n}: need equal-size 2-D tensors"));
        }
        let rowb = (x.end - x.start) / shape[0];
        fa.seek(SeekFrom::Start(x.start))
            .map_err(|e| e.to_string())?;
        fb.seek(SeekFrom::Start(y.start))
            .map_err(|e| e.to_string())?;
        let (mut ra, mut rb) = (vec![0u8; rowb as usize], vec![0u8; rowb as usize]);
        let (mut changed, mut first, mut last) = (0u64, None::<u64>, 0u64);
        for r in 0..shape[0] {
            fa.read_exact(&mut ra).map_err(|e| e.to_string())?;
            fb.read_exact(&mut rb).map_err(|e| e.to_string())?;
            if ra != rb {
                changed += 1;
                first.get_or_insert(r);
                last = r;
            }
        }
        println!(
            "{}",
            json!({"tensor": n, "rows": shape[0], "changed_rows": changed, "first": first, "last": last})
        );
    }
    Ok(())
}

fn diff(out: &Path, a: &Path, b: &Path) -> Res<()> {
    let tdir = out.join("tensors");
    let ((ma, sa), (mb, sb)) = (tensor_map(a, &tdir)?, tensor_map(b, &tdir)?);
    let (mut same, mut dif, mut oa, mut ob) = (0u64, vec![], vec![], vec![]);
    for (k, (h, s, _)) in &ma {
        match mb.get(k) {
            Some((h2, s2, _)) if h == h2 && s == s2 => same += 1,
            Some(_) => dif.push(k.clone()),
            None => oa.push(k.clone()),
        }
    }
    for k in mb.keys() {
        if !ma.contains_key(k) {
            ob.push(k.clone());
        }
    }
    let shards_of = |m: &BTreeMap<String, (String, String, String)>, ks: &[String]| -> Value {
        let mut s: BTreeMap<&str, u32> = BTreeMap::new();
        for k in ks {
            *s.entry(m[k].2.as_str()).or_default() += 1;
        }
        json!(s)
    };
    let mut classes: BTreeMap<&str, [u64; 4]> = BTreeMap::new();
    for k in ma.keys().chain(mb.keys().filter(|k| !ma.contains_key(*k))) {
        let c = classes.entry(class(k)).or_default();
        match (ma.get(k), mb.get(k)) {
            (Some((h, s, _)), Some((h2, s2, _))) if h == h2 && s == s2 => c[0] += 1,
            (Some(_), Some(_)) => c[1] += 1,
            (Some(_), None) => c[2] += 1,
            _ => c[3] += 1,
        }
    }
    let classes: Map<String, Value> = classes
        .into_iter()
        .map(|(k, v)| {
            (
                k.to_string(),
                json!({"identical": v[0], "different": v[1], "only_a": v[2], "only_b": v[3]}),
            )
        })
        .collect();
    let r = json!({
        "classes": classes,
        "a": a.file_name().unwrap().to_string_lossy(), "b": b.file_name().unwrap().to_string_lossy(),
        "tensors_a": ma.len(), "tensors_b": mb.len(), "shadowed_copies_a": sa, "shadowed_copies_b": sb, "identical": same,
        "different": dif.len(), "only_a": oa.len(), "only_b": ob.len(),
        "different_by_pattern": group(&dif), "different_in_shards_of_b": shards_of(&mb, &dif),
        "only_a_by_pattern": group(&oa), "only_b_by_pattern": group(&ob),
    });
    println!("{}", serde_json::to_string_pretty(&r).unwrap());
    Ok(())
}

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let r = match a.first().map(String::as_str) {
        Some("scan") if a.len() >= 3 => scan(Path::new(&a[1]), &a[2..]),
        Some("stream") if a.len() == 4 => {
            // zprov stream <out> <size> <name>: hash a safetensors stream on stdin (e.g. curl -L url | zprov stream ...)
            let size: u64 = a[2].parse().unwrap_or(0);
            hash_reader(&mut std::io::stdin().lock(), size, true, Path::new(&a[1]))
                .map(|v| println!("{} {}", v["sha256"].as_str().unwrap_or(""), a[3]))
        }
        Some("agg") if a.len() == 3 => agg(Path::new(&a[1]), Path::new(&a[2])),
        Some("rowdiff") if a.len() >= 4 => rowdiff(Path::new(&a[1]), Path::new(&a[2]), &a[3..]),
        Some("diff") if a.len() == 4 => diff(Path::new(&a[1]), Path::new(&a[2]), Path::new(&a[3])),
        _ => Err("usage: zprov scan <out> <dir>... | zprov stream <out> <size> <name> | zprov agg <out> <files.json> | zprov rowdiff <a> <b> <tensor>... | zprov diff <out> <a.files.json> <b.files.json>".into()),
    };
    if let Err(e) = r {
        eprintln!("zprov: {e}");
        std::process::exit(1);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn st(tensors: &[(&str, &[u8], u64)], pad: usize) -> Vec<u8> {
        // tensors: (name, bytes, start offset); layout is exactly as given.
        let mut h = Map::new();
        for (n, b, s) in tensors {
            h.insert(
                n.to_string(),
                json!({"dtype": "U8", "shape": [b.len()], "data_offsets": [s, s + b.len() as u64]}),
            );
        }
        let hb = serde_json::to_vec(&Value::Object(h)).unwrap();
        let mut f = (hb.len() as u64).to_le_bytes().to_vec();
        f.extend(hb);
        let mut data = vec![0u8; pad];
        for (_, b, s) in tensors {
            let s = *s as usize;
            if data.len() < s + b.len() {
                data.resize(s + b.len(), 0);
            }
            data[s..s + b.len()].copy_from_slice(b);
        }
        f.extend(data);
        f
    }

    fn run(bytes: &[u8]) -> Value {
        let out = std::env::temp_dir().join(format!(
            "zprov-test-{}",
            hex(&Sha256::digest(bytes))[..12].to_string()
        ));
        let v = hash_reader(&mut &bytes[..], bytes.len() as u64, true, &out).unwrap();
        let t: Value = serde_json::from_slice(
            &fs::read(
                out.join("tensors")
                    .join(format!("{}.json", v["sha256"].as_str().unwrap())),
            )
            .unwrap(),
        )
        .unwrap();
        fs::remove_dir_all(&out).unwrap();
        json!({"file": v, "tensors": t})
    }

    #[test]
    fn file_and_tensor_hashes_match_sha256_of_the_bytes() {
        let f = st(&[("a", b"hello", 0), ("b", b"world!", 5)], 0);
        let r = run(&f);
        assert_eq!(r["file"]["sha256"], hex(&Sha256::digest(&f)));
        assert_eq!(r["tensors"]["a"]["sha256"], hex(&Sha256::digest(b"hello")));
        assert_eq!(r["tensors"]["b"]["sha256"], hex(&Sha256::digest(b"world!")));
    }

    #[test]
    fn gaps_between_tensors_still_hash_the_whole_file() {
        let f = st(&[("a", b"xx", 0), ("b", b"yy", 10)], 0);
        let r = run(&f);
        assert_eq!(r["file"]["sha256"], hex(&Sha256::digest(&f)));
        assert_eq!(r["tensors"]["b"]["sha256"], hex(&Sha256::digest(b"yy")));
    }

    #[test]
    fn shared_storage_is_hashed_from_memory() {
        // Two tensors over the same bytes.
        let f = st(&[("a", b"abcd", 0), ("b", b"abcd", 0)], 0);
        let r = run(&f);
        assert_eq!(r["file"]["sha256"], hex(&Sha256::digest(&f)));
        assert_eq!(r["tensors"]["a"], r["tensors"]["b"]);
    }

    #[test]
    fn group_collapses_layer_expert_and_shard_indices() {
        let names: Vec<String> = [
            "m.layers.24.mlp.experts.0.up.weight",
            "m.layers.25.mlp.experts.9.up.weight",
            "m.layers.1.ple.x.shard_7.weight",
            "lm_head.weight",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        let g = group(&names);
        assert_eq!(
            g["m.layers.*.mlp.experts.*.up.weight"]["layers"],
            json!([24, 25])
        );
        assert_eq!(g["m.layers.*.mlp.experts.*.up.weight"]["tensors"], 2);
        assert_eq!(g["m.layers.*.ple.x.shard_*.weight"]["tensors"], 1);
        assert_eq!(g["lm_head.weight"]["tensors"], 1);
    }

    #[test]
    fn classes_put_mtp_and_visual_before_their_substrings() {
        assert_eq!(class("mtp.layers.0.mlp.experts.down_proj"), "mtp");
        assert_eq!(class("model.visual.blocks.0.attn.qkv.weight"), "visual");
        assert_eq!(
            class("model.language_model.layers.3.ple.ple_embedding.ngram_embedding.shard_1.weight"),
            "ple"
        );
        assert_eq!(
            class("model.language_model.layers.3.mlp.shared_expert.up_proj.weight"),
            "shared_expert"
        );
    }
}
