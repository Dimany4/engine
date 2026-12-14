//! Verification receipt: the Engine's own record of a suite it ran.
//!
//! Every number is measured by the engine (`Usage`) or by the runner's clock. A metric the engine
//! did not measure is `None`, never a default or an estimate. Times are integer microseconds and
//! the hashed body holds no floats, so the digest is identical in Rust and JS.
//!
//! Hash: `receipt_sha256` is SHA-256 over the canonical JSON of the receipt without
//! `receipt_sha256` and without `items[].output` (keys sorted recursively, compact separators,
//! UTF-8), prefixed `sha256:`.
//!
//! Weights digest: one file hashes its bytes (`"file"`). Several files are sorted by path, each
//! hashed, and the manifest `"<hex>  <file name>\n"` per file, in that order, is hashed
//! (`"sharded-manifest"`). Missing files give `None`, never a hash of a name.

use std::{
    collections::HashMap,
    future::Future,
    io::Read,
    path::{Path, PathBuf},
    sync::Mutex,
    time::{Instant, SystemTime},
};

use anyhow::{bail, Context, Result};
use serde::Serialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::{pipeline::ModelPaths, Usage};

pub const SCHEMA: &str = "hanzo.verification-receipt/1";

/// What the harness does, hashed into every receipt as `harness_sha256`. Change it when the
/// protocol changes.
const HARNESS_SPEC: &str = "hanzo.verification-harness/1;sequential;temperature=0;\
chat-completions-path;times=engine-usage-microseconds;\
grade=none|exact(trim,collapse-whitespace,lowercase)|regex(full-match);empty-output-is-incorrect";

/// How a suite item is graded. `None` leaves the item ungraded.
#[derive(Clone, Copy, Debug)]
pub enum Grader {
    None,
    Exact(&'static str),
    Regex(&'static str),
}

impl Grader {
    fn name(self) -> &'static str {
        match self {
            Grader::None => "none",
            Grader::Exact(_) => "exact",
            Grader::Regex(_) => "regex",
        }
    }

    /// `None` when ungraded. Empty output is never correct.
    pub fn grade(self, output: &str) -> Result<Option<bool>> {
        let correct = match self {
            Grader::None => return Ok(None),
            Grader::Exact(expected) => normalize(output) == normalize(expected),
            Grader::Regex(pattern) => regex::Regex::new(&format!("\\A(?:{pattern})\\z"))
                .context("invalid grader pattern")?
                .is_match(output),
        };
        Ok(Some(correct && !output.trim().is_empty()))
    }
}

fn normalize(s: &str) -> String {
    s.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

#[derive(Clone, Copy, Debug)]
pub struct Item {
    pub id: &'static str,
    pub prompt: &'static str,
    pub grader: Grader,
}

#[derive(Clone, Copy, Debug)]
pub struct Suite {
    pub id: &'static str,
    pub revision: &'static str,
    pub default_max_tokens: usize,
    pub items: &'static [Item],
}

/// Suites shipped in the engine. A suite needs a revision-pinned dataset to appear here.
pub const SUITES: &[Suite] = &[Suite {
    id: "quick-perf",
    revision: "1",
    default_max_tokens: 128,
    items: &[Item {
        id: "primes-16",
        prompt: "Verify deterministic local inference by listing the first 16 prime numbers in ascending order.",
        grader: Grader::None,
    }],
}];

/// The suite named `id`, or why it cannot run.
pub fn find_suite(id: &str) -> Result<&'static Suite> {
    let suite = SUITES
        .iter()
        .find(|s| s.id == id)
        .with_context(|| format!("unknown suite `{id}`"))?;
    if suite.items.is_empty() {
        bail!("suite `{id}` has no bundled items");
    }
    Ok(suite)
}

impl Suite {
    fn dataset_value(&self) -> Value {
        let items: Vec<Value> = self
            .items
            .iter()
            .map(|i| {
                let mut grader = json!({ "type": i.grader.name() });
                match i.grader {
                    Grader::None => {}
                    Grader::Exact(expected) => grader["expected"] = json!(expected),
                    Grader::Regex(pattern) => grader["pattern"] = json!(pattern),
                }
                json!({ "id": i.id, "prompt": i.prompt, "grader": grader })
            })
            .collect();
        json!({ "id": self.id, "revision": self.revision, "items": items })
    }

    pub fn dataset_sha256(&self) -> String {
        sha256_value(&self.dataset_value())
    }
}

/// Files a pipeline was loaded from.
#[derive(Clone, Debug, Default)]
pub struct ModelArtifacts {
    pub weights: Vec<PathBuf>,
    /// `None` when the tokenizer is not a separate file (GGUF embeds it).
    pub tokenizer: Option<PathBuf>,
}

impl ModelArtifacts {
    pub(crate) fn from_paths(paths: &dyn ModelPaths) -> Self {
        let tokenizer = paths.get_tokenizer_filename();
        Self {
            weights: paths.get_weight_filenames().to_vec(),
            tokenizer: (!tokenizer.as_os_str().is_empty()).then(|| tokenizer.clone()),
        }
    }
}

fn hex_digest(path: &Path) -> Result<Option<String>> {
    let mut file = match std::fs::File::open(path) {
        Ok(f) => f,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(e) => return Err(e).with_context(|| format!("open {}", path.display())),
    };
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = file
            .read(&mut buf)
            .with_context(|| format!("read {}", path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(Some(hex::encode(hasher.finalize())))
}

/// SHA-256 of one file's bytes as `sha256:<hex>`; `None` when it does not exist.
pub fn file_sha256(path: &Path) -> Result<Option<String>> {
    Ok(hex_digest(path)?.map(|h| format!("sha256:{h}")))
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WeightsDigest {
    pub sha256: String,
    pub scheme: &'static str,
}

/// Digest of the weight files by the scheme in the module docs; `None` when there are no files
/// or any is missing.
pub fn weights_sha256(files: &[PathBuf]) -> Result<Option<WeightsDigest>> {
    if files.is_empty() {
        return Ok(None);
    }
    let mut sorted = files.to_vec();
    sorted.sort();
    let mut digests = Vec::with_capacity(sorted.len());
    for path in &sorted {
        match hex_digest(path)? {
            Some(h) => digests.push(h),
            None => return Ok(None),
        }
    }
    if let [only] = digests.as_slice() {
        return Ok(Some(WeightsDigest {
            sha256: format!("sha256:{only}"),
            scheme: "file",
        }));
    }
    let mut manifest = String::new();
    for (path, digest) in sorted.iter().zip(&digests) {
        let name = path
            .file_name()
            .map(|n| n.to_string_lossy())
            .unwrap_or_default();
        manifest.push_str(&format!("{digest}  {name}\n"));
    }
    Ok(Some(WeightsDigest {
        sha256: format!(
            "sha256:{}",
            hex::encode(Sha256::digest(manifest.as_bytes()))
        ),
        scheme: "sharded-manifest",
    }))
}

type FileStamp = (PathBuf, u64, Option<SystemTime>);

static WEIGHTS_CACHE: Mutex<Option<HashMap<Vec<FileStamp>, Option<WeightsDigest>>>> =
    Mutex::new(None);

/// [`weights_sha256`], computed once per set of files (path, size, mtime).
pub fn cached_weights_sha256(files: &[PathBuf]) -> Result<Option<WeightsDigest>> {
    let stamp: Vec<FileStamp> = files
        .iter()
        .map(|p| {
            let meta = std::fs::metadata(p).ok();
            (
                p.clone(),
                meta.as_ref().map_or(0, |m| m.len()),
                meta.and_then(|m| m.modified().ok()),
            )
        })
        .collect();
    if let Some(hit) = WEIGHTS_CACHE
        .lock()
        .map_err(|_| anyhow::anyhow!("weights digest cache poisoned"))?
        .get_or_insert_with(HashMap::new)
        .get(&stamp)
    {
        return Ok(hit.clone());
    }
    let digest = weights_sha256(files)?;
    WEIGHTS_CACHE
        .lock()
        .map_err(|_| anyhow::anyhow!("weights digest cache poisoned"))?
        .get_or_insert_with(HashMap::new)
        .insert(stamp, digest.clone());
    Ok(digest)
}

/// Canonical JSON: keys sorted recursively, compact, integers only.
pub fn canonical_json(value: &Value) -> Result<String> {
    fn write(v: &Value, out: &mut String) -> Result<()> {
        match v {
            Value::Object(map) => {
                let mut keys: Vec<&String> = map.keys().collect();
                keys.sort();
                out.push('{');
                for (i, k) in keys.into_iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    out.push_str(&serde_json::to_string(k)?);
                    out.push(':');
                    write(&map[k], out)?;
                }
                out.push('}');
            }
            Value::Array(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(',');
                    }
                    write(item, out)?;
                }
                out.push(']');
            }
            Value::Number(n) if n.is_f64() => bail!("floats are not allowed in a hashed body"),
            other => out.push_str(&serde_json::to_string(other)?),
        }
        Ok(())
    }
    let mut out = String::new();
    write(value, &mut out)?;
    Ok(out)
}

fn sha256_value(value: &Value) -> String {
    let canonical = canonical_json(value).expect("suite definitions hold no floats");
    format!(
        "sha256:{}",
        hex::encode(Sha256::digest(canonical.as_bytes()))
    )
}

/// What one generation returned: the text and the engine's own usage.
pub struct Generation {
    pub text: String,
    pub usage: Usage,
}

/// Metrics the engine measured for one item; `None` where it did not.
#[derive(Debug, PartialEq, Eq)]
pub struct Metrics {
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    pub cached_prompt_tokens: Option<u64>,
    pub ttft_us: Option<u64>,
    pub prefill_us: Option<u64>,
    pub decode_us: Option<u64>,
}

fn micros(seconds: f32) -> Option<u64> {
    let us = (f64::from(seconds) * 1e6).round();
    (seconds.is_finite() && us >= 1.0).then_some(us as u64)
}

/// Prefill time is the engine's prompt-step time, so `ttft_us` is the prompt step's end: the
/// first token is sampled from the prefill logits. Scheduler queue wait is not included, and the
/// engine counts in milliseconds. A zero timing is "not measured".
pub fn metrics(usage: &Usage) -> Metrics {
    let count = |n: usize| (n > 0).then_some(n as u64);
    let prefill_us = micros(usage.total_prompt_time_sec);
    Metrics {
        prompt_tokens: count(usage.prompt_tokens),
        completion_tokens: count(usage.completion_tokens),
        cached_prompt_tokens: count(usage.cached_prompt_tokens),
        ttft_us: prefill_us,
        prefill_us,
        decode_us: micros(usage.total_completion_time_sec),
    }
}

#[derive(Serialize)]
pub struct EngineInfo {
    pub version: String,
    pub revision: Option<String>,
}

#[derive(Serialize)]
pub struct ModelInfo {
    pub id: String,
    pub weights_sha256: Option<String>,
    pub weights_scheme: Option<&'static str>,
    pub tokenizer_sha256: Option<String>,
    pub quantization: Option<String>,
    pub context_length: Option<u64>,
}

#[derive(Serialize)]
struct SuiteInfo {
    id: &'static str,
    dataset_sha256: String,
    harness_sha256: String,
    items_total: usize,
    items_executed: usize,
}

#[derive(Serialize)]
struct Sampling {
    temperature: u8,
    max_tokens: usize,
}

#[derive(Serialize)]
pub struct ItemResult {
    pub id: String,
    pub prompt_tokens: Option<u64>,
    pub completion_tokens: Option<u64>,
    pub cached_prompt_tokens: Option<u64>,
    pub ttft_us: Option<u64>,
    pub prefill_us: Option<u64>,
    pub decode_us: Option<u64>,
    pub total_us: u64,
    pub grader: &'static str,
    pub correct: Option<bool>,
    pub output_sha256: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub output: Option<String>,
}

#[derive(Serialize)]
pub struct Receipt {
    schema: &'static str,
    engine: EngineInfo,
    model: ModelInfo,
    suite: SuiteInfo,
    sampling: Sampling,
    items: Vec<ItemResult>,
    started_at: String,
    ended_at: String,
    receipt_sha256: String,
}

/// The hash a receipt carries: canonical JSON of `body` minus `receipt_sha256` and
/// `items[].output`.
pub fn receipt_sha256(body: &Value) -> Result<String> {
    let mut body = body.clone();
    if let Some(map) = body.as_object_mut() {
        map.remove("receipt_sha256");
        if let Some(Value::Array(items)) = map.get_mut("items") {
            for item in items {
                if let Some(item) = item.as_object_mut() {
                    item.remove("output");
                }
            }
        }
    }
    Ok(format!(
        "sha256:{}",
        hex::encode(Sha256::digest(canonical_json(&body)?.as_bytes()))
    ))
}

fn now() -> String {
    chrono::Utc::now().to_rfc3339_opts(chrono::SecondsFormat::Micros, true)
}

/// Runs every item of `suite` in order at temperature 0 through `generate`. Any failed item
/// fails the whole run; no partial receipt exists.
pub async fn run_suite<G, Fut>(
    suite: &Suite,
    engine: EngineInfo,
    model: ModelInfo,
    max_tokens: usize,
    include_outputs: bool,
    mut generate: G,
) -> Result<Receipt>
where
    G: FnMut(&'static str, usize) -> Fut,
    Fut: Future<Output = Result<Generation>>,
{
    let started_at = now();
    let mut items = Vec::with_capacity(suite.items.len());
    for item in suite.items {
        let clock = Instant::now();
        let generation = generate(item.prompt, max_tokens)
            .await
            .with_context(|| format!("item `{}` failed", item.id))?;
        let total_us = clock.elapsed().as_micros() as u64;
        let m = metrics(&generation.usage);
        items.push(ItemResult {
            id: item.id.to_string(),
            prompt_tokens: m.prompt_tokens,
            completion_tokens: m.completion_tokens,
            cached_prompt_tokens: m.cached_prompt_tokens,
            ttft_us: m.ttft_us,
            prefill_us: m.prefill_us,
            decode_us: m.decode_us,
            total_us,
            grader: item.grader.name(),
            correct: item.grader.grade(&generation.text)?,
            output_sha256: format!(
                "sha256:{}",
                hex::encode(Sha256::digest(generation.text.as_bytes()))
            ),
            output: include_outputs.then_some(generation.text),
        });
    }
    let mut receipt = Receipt {
        schema: SCHEMA,
        engine,
        model,
        suite: SuiteInfo {
            id: suite.id,
            dataset_sha256: suite.dataset_sha256(),
            harness_sha256: format!(
                "sha256:{}",
                hex::encode(Sha256::digest(HARNESS_SPEC.as_bytes()))
            ),
            items_total: suite.items.len(),
            items_executed: items.len(),
        },
        sampling: Sampling {
            temperature: 0,
            max_tokens,
        },
        items,
        started_at,
        ended_at: now(),
        receipt_sha256: String::new(),
    };
    receipt.receipt_sha256 = receipt_sha256(&serde_json::to_value(&receipt)?)?;
    Ok(receipt)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic(n: usize) -> Suite {
        let items: Vec<Item> = (0..n)
            .map(|i| Item {
                id: Box::leak(format!("q{i}").into_boxed_str()),
                prompt: "p",
                grader: Grader::None,
            })
            .collect();
        Suite {
            id: "synthetic",
            revision: "1",
            default_max_tokens: 8,
            items: Box::leak(items.into_boxed_slice()),
        }
    }

    fn info() -> (EngineInfo, ModelInfo) {
        (
            EngineInfo {
                version: "0.0.0".into(),
                revision: None,
            },
            ModelInfo {
                id: "m".into(),
                weights_sha256: None,
                weights_scheme: None,
                tokenizer_sha256: None,
                quantization: None,
                context_length: None,
            },
        )
    }

    fn usage(prompt_sec: f32, completion_sec: f32) -> Usage {
        Usage {
            prompt_tokens: 12,
            completion_tokens: 30,
            total_prompt_time_sec: prompt_sec,
            total_completion_time_sec: completion_sec,
            ..Default::default()
        }
    }

    #[tokio::test]
    async fn runner_executes_exactly_n_items_for_24_and_64() {
        for n in [24usize, 64] {
            let suite = synthetic(n);
            let mut calls = 0usize;
            let (e, m) = info();
            let receipt = run_suite(&suite, e, m, 8, false, |_, _| {
                calls += 1;
                async {
                    Ok(Generation {
                        text: "x".into(),
                        usage: usage(0.01, 0.02),
                    })
                }
            })
            .await
            .unwrap();
            let v = serde_json::to_value(&receipt).unwrap();
            assert_eq!(calls, n);
            assert_eq!(v["suite"]["items_total"], n);
            assert_eq!(v["suite"]["items_executed"], n);
            assert_eq!(v["items"].as_array().unwrap().len(), n);
        }
    }

    #[tokio::test]
    async fn failing_item_aborts_with_no_receipt() {
        let suite = synthetic(5);
        let mut calls = 0usize;
        let (e, m) = info();
        let result = run_suite(&suite, e, m, 8, false, |_, _| {
            calls += 1;
            let fail = calls == 3;
            async move {
                if fail {
                    bail!("engine error")
                }
                Ok(Generation {
                    text: "x".into(),
                    usage: usage(0.01, 0.02),
                })
            }
        })
        .await;
        assert!(result.is_err());
        assert_eq!(calls, 3, "no item runs after the failure");
    }

    #[test]
    fn graders_exact_regex_none() {
        let exact = Grader::Exact("Hello  World");
        assert_eq!(exact.grade("  hello\nworld ").unwrap(), Some(true));
        assert_eq!(exact.grade("hello").unwrap(), Some(false));
        assert_eq!(exact.grade("").unwrap(), Some(false));
        assert_eq!(Grader::Exact("").grade("").unwrap(), Some(false));

        let re = Grader::Regex("[0-9]+");
        assert_eq!(re.grade("123").unwrap(), Some(true));
        assert_eq!(re.grade("a123").unwrap(), Some(false), "full match only");
        assert_eq!(Grader::Regex(".*").grade("").unwrap(), Some(false));

        assert_eq!(Grader::None.grade("anything").unwrap(), None);
        assert_eq!(Grader::None.grade("").unwrap(), None);
    }

    #[test]
    fn canonical_hash_is_key_order_independent_and_matches_known_digest() {
        let a: Value = serde_json::from_str(r#"{"b":[{"y":2,"x":1}],"a":"é","c":null}"#).unwrap();
        let b: Value = serde_json::from_str(r#"{"c":null,"a":"é","b":[{"x":1,"y":2}]}"#).unwrap();
        assert_eq!(
            canonical_json(&a).unwrap(),
            r#"{"a":"é","b":[{"x":1,"y":2}],"c":null}"#
        );
        assert_eq!(receipt_sha256(&a).unwrap(), receipt_sha256(&b).unwrap());
        // python3: hashlib.sha256('{"a":"é","b":[{"x":1,"y":2}],"c":null}'.encode()).hexdigest()
        assert_eq!(
            receipt_sha256(&a).unwrap(),
            "sha256:2ff93c0df80b9cd58306158f9e33a984f7626b059fe1641a6eedc7cde633ee7b"
        );
        assert!(canonical_json(&json!({"t": 1.5})).is_err());
    }

    #[test]
    fn hash_excludes_output_and_its_own_field() {
        let with: Value =
            json!({"items":[{"id":"a","output":"text"}],"receipt_sha256":"sha256:old"});
        let without: Value = json!({"items":[{"id":"a"}]});
        assert_eq!(
            receipt_sha256(&with).unwrap(),
            receipt_sha256(&without).unwrap()
        );
    }

    #[test]
    fn weights_digest_file_sharded_and_missing() {
        let dir = tempfile::tempdir().unwrap();
        let a = dir.path().join("a.safetensors");
        let b = dir.path().join("b.safetensors");
        std::fs::write(&a, b"abc").unwrap();
        std::fs::write(&b, b"def").unwrap();

        // python3: hashlib.sha256(b"abc").hexdigest()
        let abc = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
        let def = "cb8379ac2098aa165029e3938a51da0bcecfc008fd6795f401178647f96c5b34";
        let one = weights_sha256(&[a.clone()]).unwrap().unwrap();
        assert_eq!(
            one,
            WeightsDigest {
                sha256: format!("sha256:{abc}"),
                scheme: "file"
            }
        );

        let manifest = format!("{abc}  a.safetensors\n{def}  b.safetensors\n");
        let expected = format!(
            "sha256:{}",
            hex::encode(Sha256::digest(manifest.as_bytes()))
        );
        let many = weights_sha256(&[b.clone(), a.clone()]).unwrap().unwrap();
        assert_eq!(
            many,
            WeightsDigest {
                sha256: expected,
                scheme: "sharded-manifest"
            }
        );
        assert_eq!(cached_weights_sha256(&[b, a]).unwrap().unwrap(), many);

        let missing = dir.path().join("nope.safetensors");
        assert_eq!(weights_sha256(&[missing.clone()]).unwrap(), None);
        assert_eq!(weights_sha256(&[]).unwrap(), None);
        assert_eq!(file_sha256(&missing).unwrap(), None);
    }

    #[test]
    fn zero_or_absent_timings_are_null_not_zero() {
        let m = metrics(&Usage::default());
        assert_eq!(
            m,
            Metrics {
                prompt_tokens: None,
                completion_tokens: None,
                cached_prompt_tokens: None,
                ttft_us: None,
                prefill_us: None,
                decode_us: None,
            }
        );
        let m = metrics(&usage(0.25, 0.0));
        assert_eq!(m.prefill_us, Some(250_000));
        assert_eq!(m.ttft_us, Some(250_000));
        assert_eq!(m.decode_us, None);
        assert_eq!(m.prompt_tokens, Some(12));
        assert_eq!(metrics(&usage(f32::NAN, -1.0)).prefill_us, None);
    }

    #[test]
    fn unknown_suite_is_an_error_and_quick_perf_is_bundled() {
        assert!(find_suite("zen7-independent-qualification").is_err());
        assert!(find_suite("").is_err());
        let s = find_suite("quick-perf").unwrap();
        assert_eq!(s.items.len(), 1);
        assert_eq!(s.default_max_tokens, 128);
    }
}
