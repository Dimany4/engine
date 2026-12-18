//! Track 5. Qualify scoped learning on one frozen, isolated engine.
//!
//! Supply --workload FILE --json NEW_RECEIPT [model subcommand]. Paths in the
//! workspace JSON are relative to FILE. Use real, independently verified fixtures.
//! All token arrays are exact tokenizer IDs, all bundles are CompressedDeltaBundle
//! files with parent_base_sha256, and the .hmem bank must be private.
//!
//! See LEARNING.md for the workload schema, a sample invocation and receipt semantics.
//!
//! Hash the fixed --n-gen greedy output token IDs as consecutive little-endian
//! u32s on an independently qualified reference. Choose a discriminating prompt:
//! all four project outputs must differ from one another and base, and the stack
//! must differ from either component. The revision prompt must distinguish v1/v2.
//! The receipt includes timing and digests, never inputs or generated text.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Instant;

use anyhow::{ensure, Context, Result};
use clap::Parser;
use hanzo_bench::coupled::{percentile_ms, run_one_coupled_tokens, CoupledRep, CoupledShape};
use hanzo_engine::memory::RequestMemoryScope;
use hanzo_engine::zen7::CompressedDeltaSpec;
use hanzo_engine::{
    get_auto_device_map_params, get_model_dtype, initialize_logging, paged_attn_supported, Builder,
    DefaultSchedulerMethod, DeviceMapSetting, Hanzo, LearningModelIdentity, Loader, LoaderBuilder,
    MemoryGpuConfig, ModelSelected, PagedAttentionConfig, SchedulerConfig, TokenSource,
};
use hanzo_ml::Device;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tokio::sync::oneshot;
use tokio::task::JoinSet;

#[path = "track5/gates.rs"]
mod gates;
use gates::*;

#[derive(Parser)]
#[command(
    about = "Continuous learning inference qualification. See the source header for the workload schema."
)]
struct Args {
    #[command(subcommand)]
    model: ModelSelected,
    /// Path to the private qualification workload JSON.
    #[arg(long)]
    workload: PathBuf,
    /// New output file. Existing receipts are never overwritten.
    #[arg(long)]
    json: PathBuf,
    #[arg(long, default_value_t = 128)]
    n_gen: usize,
    /// Alternating forward/reverse sweeps after warmup.
    #[arg(long, default_value_t = 4)]
    repetitions: usize,
    /// Total cache token budget shared between four project streams.
    #[arg(long, default_value_t = 8192)]
    paged_ctxt_len: usize,
    #[arg(long, default_value_t = 42)]
    seed: u64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Workload {
    coder_bundle: PathBuf,
    personal_bundle: PathBuf,
    project_bundles: [PathBuf; 4],
    next_revision_bundle: PathBuf,
    correction_bank: PathBuf,
    correction_prompt: Vec<u32>,
    correction_target: Vec<u32>,
    revision_prompt: Vec<u32>,
    revision_target: Vec<u32>,
    retrieval_key: String,
    prompt: Vec<u32>,
    reference_sha256: BTreeMap<String, String>,
}

fn token_hash(ids: &[u32]) -> String {
    let mut hash = Sha256::new();
    for id in ids {
        hash.update(id.to_le_bytes());
    }
    format!("{:x}", hash.finalize())
}

#[derive(Serialize)]
struct CompileEvidence {
    // Relative to this stream's wall clock, measured outside the engine mutex.
    start_ms: f64,
    finish_ms: f64,
    earliest_last_token_ms: f64,
    engine_compile_ms: f64,
    edit_positions: usize,
    rank: usize,
    content_sha256: String,
}

#[derive(Serialize)]
struct ConcurrentBatch {
    projects: usize,
    rep: usize,
    wall_ms: f64,
    decode_overlap_lower_bound_ms: f64,
    aggregate_completion_tokens_per_s: f64,
    // Counter snapshots are process-global. Per-stream counters in a batch overlap.
    streams: BTreeMap<String, CoupledRep>,
    batch_telemetry: hanzo_engine::zen7_telemetry::Zen7PerfSnapshot,
}

#[derive(Serialize)]
struct Check {
    metric: &'static str,
    target: &'static str,
    measured: f64,
    passed: bool,
}

#[derive(Default, Serialize)]
struct Evidence {
    runs: BTreeMap<String, Vec<CoupledRep>>,
    batches: Vec<ConcurrentBatch>,
    compilations: Vec<CompileEvidence>,
    retrieval_ms: Vec<f64>,
    bundle_sha256: BTreeMap<String, String>,
    bank_content_sha256: String,
    resident_delta_bytes: u64,
    bytes_after_unmount: u64,
    target_checks: Vec<Check>,
}

impl Evidence {
    fn add(&mut self, label: &str, rep: CoupledRep) {
        self.runs.entry(label.into()).or_default().push(rep);
    }

    fn check(&mut self, metric: &'static str, target: &'static str, measured: f64, passed: bool) {
        self.target_checks.push(Check {
            metric,
            target,
            measured,
            passed: passed && measured.is_finite(),
        });
    }

    fn matches(&self, name: &str, expected: &str) -> bool {
        self.runs.get(name).is_some_and(|runs| {
            !runs.is_empty() && runs.iter().all(|r| r.output_sha256 == expected)
        })
    }

    fn p95(&self, name: &str, per_token: bool) -> f64 {
        let runs = &self.runs[name];
        let samples: Vec<_> = if per_token {
            runs.iter().flat_map(|r| r.itl_ms.iter().copied()).collect()
        } else {
            runs.iter().map(|r| r.e2e_ms).collect()
        };
        percentile_ms(&samples, 95.)
    }
}

fn verify_rep(rep: &CoupledRep) -> bool {
    !rep.host_contention_detected
        && rep.contention_check_available
        && rep.prompt_tokens > 0
        && rep.generated_tokens > 0
        && rep.ttft_ms.is_finite()
        && rep.ttft_ms > 0.0
        && rep.itl_ms.iter().all(|t| t.is_finite() && *t >= 0.)
        && rep.e2e_ms.is_finite()
        && rep.e2e_ms > 0.0
        && (rep.generated_tokens == 1
            || (rep.inter_token_times_valid
                && rep.itl_ms.len() == rep.generated_tokens - 1
                && rep.decode_tok_per_s.is_finite()
                && rep.decode_tok_per_s > 0.0))
}

struct Bench<'a> {
    engine: Arc<Hanzo>,
    workload: &'a Workload,
    generation: usize,
}

impl Bench<'_> {
    async fn run(
        &self,
        label: &str,
        prompt: &[u32],
        n_gen: usize,
        rep: usize,
        sku: Option<&str>,
        namespace: Option<&str>,
    ) -> Result<CoupledRep> {
        let namespaces = namespace.map(str::to_owned).into_iter().collect::<Vec<_>>();
        let shape = CoupledShape {
            label: label.into(),
            n_prompt: prompt.len(),
            n_gen,
            cached_prefix: 0,
        };
        run_one_coupled_tokens(
            &self.engine,
            &shape,
            rep,
            sku,
            Some(&namespaces),
            format!("track5-{label}-{rep}"),
            prompt.to_vec(),
            None,
        )
        .await
    }

    async fn single(&self, label: &str, rep: usize) -> Result<CoupledRep> {
        self.run(
            label,
            &self.workload.prompt,
            self.generation,
            rep,
            (label != BASE).then_some(label),
            None,
        )
        .await
    }

    async fn concurrent(&self, count: usize, rep: usize) -> Result<ConcurrentBatch> {
        let barrier = Arc::new(tokio::sync::Barrier::new(count));
        let mut tasks = JoinSet::new();
        let prior = hanzo_engine::zen7_telemetry::snapshot();
        let start = Instant::now();
        for &sku in &PROJECTS[..count] {
            let engine = Arc::clone(&self.engine);
            let tokens = self.workload.prompt.clone();
            let barrier = barrier.clone();
            let shape = CoupledShape {
                label: format!("concurrent-{count}"),
                n_prompt: tokens.len(),
                n_gen: self.generation,
                cached_prefix: 0,
            };
            tasks.spawn(async move {
                barrier.wait().await;
                // Intentionally identical salt across tenants. The runtime must
                // enforce its own revision and tenant separation.
                let began = start.elapsed().as_secs_f64() * 1e3;
                let r = run_one_coupled_tokens(
                    &engine,
                    &shape,
                    rep,
                    Some(sku),
                    Some(&[]),
                    format!("batch-{count}-{rep}"),
                    tokens,
                    None,
                )
                .await?;
                let ended = start.elapsed().as_secs_f64() * 1e3;
                // Bracket the actual submit instant without sharing clock state
                // between requests. Charge all caller overhead against overlap.
                let first_upper = ended - r.e2e_ms + r.ttft_ms;
                let last_lower = began + r.ttft_ms + r.itl_ms.iter().sum::<f64>();
                Ok::<_, anyhow::Error>((sku.to_owned(), r, first_upper, last_lower))
            });
        }
        let mut streams = BTreeMap::new();
        let mut bounds = (0.0_f64, f64::INFINITY);
        while let Some(res) = tasks.join_next().await {
            let (sku, stream, first, last) = res??;
            bounds = (bounds.0.max(first), bounds.1.min(last));
            streams.insert(sku, stream);
        }
        let wall_ms = start.elapsed().as_secs_f64() * 1e3;
        ensure!(
            streams.len() == count && wall_ms > 0.,
            "incomplete concurrent sample"
        );
        let total = streams.values().map(|r| r.generated_tokens).sum::<usize>();
        Ok(ConcurrentBatch {
            projects: count,
            rep,
            wall_ms,
            decode_overlap_lower_bound_ms: (bounds.1 - bounds.0).max(0.),
            aggregate_completion_tokens_per_s: 1e3 * total as f64 / wall_ms,
            streams,
            batch_telemetry: hanzo_engine::zen7_telemetry::snapshot().delta_since(&prior),
        })
    }

    async fn interference(
        &self,
        rep: usize,
        base_hash: &str,
    ) -> Result<(CoupledRep, CompileEvidence)> {
        let dir = tempfile::tempdir()?;
        let path = dir.path().join("background.safetensors");
        let engine = self.engine.clone();
        let shape = CoupledShape {
            label: "background".into(),
            n_prompt: self.workload.prompt.len(),
            n_gen: self.generation,
            cached_prefix: 0,
        };
        let (tx, rx) = oneshot::channel();
        let start = Instant::now();
        let parent = base_hash.to_owned();
        let compile = tokio::spawn(async move {
            rx.await.context("decode ended before first token")?;
            tokio::task::spawn_blocking(move || {
                let _keep_dir = dir;
                let start_ms = start.elapsed().as_secs_f64() * 1e3;
                let report = tokio::runtime::Handle::current()
                    .block_on(
                        engine
                            .neural_edit()
                            .fact(
                                "Which color identifies the test project Track Five?",
                                "Cobalt",
                            )
                            .parent_base_sha256(parent)
                            .apply(&path),
                    )
                    .map_err(anyhow::Error::msg)?;
                let finish_ms = start.elapsed().as_secs_f64() * 1e3;
                let spec = CompressedDeltaSpec::from_path("background", path)?;
                Ok::<_, anyhow::Error>((start_ms, finish_ms, report, spec.content_sha256))
            })
            .await?
        });
        let stream = run_one_coupled_tokens(
            &self.engine,
            &shape,
            rep,
            None,
            Some(&[]),
            format!("background-{rep}"),
            self.workload.prompt.clone(),
            Some(tx),
        )
        .await;
        let (start_ms, finish_ms, report, content_sha256) = compile.await??;
        let stream = stream?;
        let earliest_last_token_ms = stream.ttft_ms + stream.itl_ms.iter().sum::<f64>();
        Ok((
            stream,
            CompileEvidence {
                start_ms,
                finish_ms,
                earliest_last_token_ms,
                engine_compile_ms: report.elapsed_ms,
                edit_positions: report.num_edit_positions,
                rank: report.effective_rank,
                content_sha256,
            },
        ))
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    initialize_logging();
    let args = Args::parse();
    ensure!(
        args.repetitions >= 2 && args.repetitions % 2 == 0,
        "need paired forward/reverse sweeps"
    );
    ensure!(args.n_gen >= 2, "need decode tokens after prefill");
    ensure!(!args.json.exists(), "receipt already exists");
    for var in [
        "ENGINE_BASE_MODEL_SHA256",
        "ENGINE_TOKENIZER_SHA256",
        "HANZO_BASE_MODEL_SHA256",
        "HANZO_TOKENIZER_SHA256",
    ] {
        ensure!(
            std::env::var_os(var).is_none(),
            "unset {var} to measure actual artifacts"
        );
    }
    let bytes = std::fs::read(&args.workload)?;
    let workload: Workload = serde_json::from_slice(&bytes)?;
    let dir = args.workload.parent().unwrap_or(Path::new("."));
    check_references(&workload.reference_sha256)?;
    admit(workload.prompt.len(), args.n_gen, 4, args.paged_ctxt_len)?;
    admit(
        workload.correction_prompt.len(),
        workload.correction_target.len(),
        1,
        args.paged_ctxt_len,
    )?;
    admit(
        workload.revision_prompt.len(),
        workload.revision_target.len(),
        1,
        args.paged_ctxt_len,
    )?;
    ensure!(
        !workload.retrieval_key.trim().is_empty(),
        "missing retrieval key"
    );

    let dtype = get_model_dtype(&args.model)?;
    let auto_device_map_params = get_auto_device_map_params(&args.model)?;
    let loader: Box<dyn Loader> = LoaderBuilder::new(args.model.clone()).build()?;

    #[cfg(feature = "vulkan")]
    let device = Device::new_vulkan(0)?;
    #[cfg(all(feature = "rocm", not(feature = "vulkan")))]
    let device = Device::new_rocm(0)?;
    #[cfg(all(feature = "metal", not(feature = "rocm"), not(feature = "vulkan")))]
    let device = Device::new_metal(0)?;
    #[cfg(all(not(feature = "metal"), not(feature = "rocm"), not(feature = "vulkan")))]
    let device = if cfg!(feature = "cuda") {
        Device::new_cuda(0)?
    } else {
        Device::Cpu
    };
    device.set_seed(args.seed)?;

    let cache_config = if paged_attn_supported() {
        Some(PagedAttentionConfig::new(
            None,
            MemoryGpuConfig::ContextSize(args.paged_ctxt_len),
            Default::default(),
        )?)
    } else {
        None
    };

    let pipeline = loader.load_model_from_hf(
        None,
        TokenSource::CacheToken,
        &dtype,
        &device,
        false,
        DeviceMapSetting::Auto(auto_device_map_params),
        None,
        cache_config,
    )?;

    let scheduler_config = if let Some(ref cfg) = pipeline.lock().await.get_metadata().cache_config
    {
        SchedulerConfig::PagedAttentionMeta {
            max_num_seqs: 4,
            config: cfg.clone(),
        }
    } else {
        SchedulerConfig::DefaultScheduler {
            method: DefaultSchedulerMethod::Fixed(4.try_into().unwrap()),
        }
    };

    let tokenizer = pipeline
        .lock()
        .await
        .tokenizer()
        .context("missing tokenizer")?;
    let mut tokenizer_json = serde_json::to_value(tokenizer.as_ref())?;
    tokenizer_json.sort_all_objects();
    let tokenizer_digest = format!("{:x}", Sha256::digest(serde_json::to_vec(&tokenizer_json)?));
    let hanzo = Builder::new(pipeline, scheduler_config, false, None)
        .with_disable_eos_stop(true)
        .with_no_prefix_cache(false)
        .build()
        .await;
    let before = hanzo
        .learning_identity(None)
        .await
        .map_err(anyhow::Error::msg)?;
    let model = &before.model_id;
    let base_hash = before
        .base_model_sha256
        .as_deref()
        .context("unverified base checkpoint")?;
    ensure!(
        before.tokenizer_sha256.is_some() && before.ple_hash_fingerprint.is_some(),
        "need verified tokenizer and PLE fingerprint"
    );
    let status = hanzo.list_memory_banks(None).map_err(anyhow::Error::msg)?;
    ensure!(
        status.supported
            && !status.active
            && hanzo.compressed_delta_resident_bytes(None).await == Some(0),
        "start an isolated model with no mounted PLE bank or delta"
    );
    let mut evidence = Evidence::default();
    let bench = Bench {
        engine: hanzo.clone(),
        workload: &workload,
        generation: args.n_gen,
    };
    let frozen = bench
        .run("frozen", &workload.prompt, args.n_gen, 0, None, None)
        .await?;
    evidence.add("frozen", frozen);

    // Compare the same live probe before, authorized, unauthorized and unmounted.
    let cue = &workload.correction_prompt;
    let answer = token_hash(&workload.correction_target);
    let length = workload.correction_target.len();
    let control = bench
        .run("pre-correction", cue, length, 0, None, None)
        .await?;
    let old_answer = control.output_sha256.clone();
    evidence.add("pre-correction", control);
    let bank_path = dir.join(&workload.correction_bank);
    let timer = Instant::now();
    let bank = hanzo
        .mount_memory_bank(None, &bank_path)
        .map_err(anyhow::Error::msg)?
        .bank
        .context("missing mounted bank")?;
    let ns = &bank.namespace;
    ensure!(
        ns != "public" && ns != "track5-unrelated" && !ns.is_empty(),
        "need a scoped private bank"
    );
    evidence.bank_content_sha256 = bank.content_sha256.clone();
    let corrected = bench
        .run("visibility", cue, length, 0, None, Some(ns))
        .await?;
    let visibility = timer.elapsed().as_secs_f64() * 1e3;
    let visible = old_answer != answer && corrected.output_sha256 == answer;
    evidence.add("visible", corrected);
    evidence.check(
        "mount to correct generated response (ms)",
        "<1000",
        visibility,
        visible && visibility < 1000.,
    );
    let denied = bench
        .run("visibility", cue, length, 0, None, Some("track5-unrelated"))
        .await?;
    let mut leaks =
        usize::from(denied.output_sha256 != old_answer || denied.cached_prompt_tokens > 0);
    evidence.add("other-namespace", denied);
    for rep in 0..args.repetitions {
        evidence.add(
            "base_ple",
            bench
                .run(
                    "base_ple",
                    &workload.prompt,
                    args.n_gen,
                    rep,
                    None,
                    Some(ns),
                )
                .await?,
        );
    }
    let unmount = || -> Result<()> {
        let mutation = hanzo
            .unmount_memory_bank(None, &bank.bank_id, Some(ns))
            .map_err(anyhow::Error::msg)?;
        ensure!(
            mutation.removed && mutation.active_banks == 0,
            "failed to remove scoped bank"
        );
        Ok(())
    };
    unmount()?;
    evidence.add(
        "post-correction",
        bench
            .run("post-correction", cue, length, 0, None, Some(ns))
            .await?,
    );

    let sender = hanzo.get_sender(None)?;
    let mut same_channel = true;
    for (sku, path) in PROJECTS
        .into_iter()
        .zip(workload.project_bundles.iter())
        .chain([
            (CODER, &workload.coder_bundle),
            (PERSONAL, &workload.personal_bundle),
            (NEXT, &workload.next_revision_bundle),
        ])
    {
        let spec = CompressedDeltaSpec::from_path(sku, dir.join(path))?;
        ensure!(
            spec.parent_base_sha256.as_deref() == Some(base_hash),
            "incorrect lineage for {sku}"
        );
        ensure!(
            !evidence
                .bundle_sha256
                .values()
                .any(|sha| sha == &spec.content_sha256),
            "duplicate bundle for {sku}"
        );
        evidence
            .bundle_sha256
            .insert(sku.to_owned(), spec.content_sha256.clone());
        hanzo
            .register_compressed_delta_model(sku, model, spec)
            .await
            .map_err(anyhow::Error::msg)?;
        same_channel &= hanzo.get_sender(Some(sku))?.same_channel(&sender);
    }
    hanzo
        .register_compressed_delta_stack_model(STACK, model, &[CODER, PROJECTS[0]])
        .await
        .map_err(anyhow::Error::msg)?;
    same_channel &= hanzo.get_sender(Some(STACK))?.same_channel(&sender);
    let loaded = hanzo
        .learning_identity(None)
        .await
        .map_err(anyhow::Error::msg)?;
    let single_engine =
        |id: &LearningModelIdentity| id.loaded_models.len() == 1 && id.loaded_models[0] == *model;

    // Prewarm v2, return to v1, then time a resident switch through verified output.
    let prompt = &workload.revision_prompt;
    let length = workload.revision_target.len();
    let goal = token_hash(&workload.revision_target);
    let warm = bench
        .run("revision-warm", prompt, length, 0, Some(NEXT), None)
        .await?;
    evidence.add("revision-warm", warm);
    let next_bytes = hanzo
        .compressed_delta_resident_bytes(None)
        .await
        .context("missing v2 residency")?;
    let old = bench
        .run("revision", prompt, length, 0, Some(PROJECTS[0]), None)
        .await?;
    let old_hash = old.output_sha256.clone();
    evidence.add("revision-before", old);
    let bytes_before = hanzo
        .compressed_delta_resident_bytes(None)
        .await
        .context("missing delta residency")?;
    let timer = Instant::now();
    let new = bench
        .run("revision", prompt, length, 0, Some(NEXT), None)
        .await?;
    let activation = timer.elapsed().as_secs_f64() * 1e3;
    let switched = new.cached_prompt_tokens == 0
        && new.output_sha256 == goal
        && old_hash != goal
        && evidence.matches("revision-warm", &goal)
        && next_bytes > 0
        && bytes_before > next_bytes
        && hanzo.compressed_delta_resident_bytes(None).await == Some(bytes_before);
    evidence.add("revision-active", new);
    evidence.check(
        "resident revision selection to verified response (ms)",
        "<250",
        activation,
        switched && activation < 250.,
    );
    evidence.add(
        "revision-restored",
        bench
            .run(
                "revision-restored",
                prompt,
                length,
                0,
                Some(PROJECTS[0]),
                None,
            )
            .await?,
    );

    for label in SINGLE.into_iter().chain(PROJECTS.into_iter().skip(1)) {
        let r = bench.single(label, args.repetitions).await?;
        evidence.add(&format!("warm-{label}"), r);
    }
    // Alternate the order so time drift does not always favor the same SKU.
    for rep in 0..args.repetitions {
        let mut order = SINGLE;
        if rep % 2 == 1 {
            order.reverse();
        }
        for label in order {
            evidence.add(label, bench.single(label, rep).await?);
        }
        for &sku in &PROJECTS[1..] {
            evidence.add(sku, bench.single(sku, rep).await?);
        }
        for count in [2, 4] {
            let batch = bench.concurrent(count, rep).await?;
            for (sku, r) in &batch.streams {
                leaks += usize::from(
                    r.output_sha256 != workload.reference_sha256[sku] || r.cached_prompt_tokens > 0,
                );
            }
            evidence.batches.push(batch);
        }
        let (stream, compile) = bench.interference(rep, base_hash).await?;
        evidence.compilations.push(compile);
        evidence.add("background", stream);
    }

    // Retrieve actual authorized material, include it in the prompt, and time
    // lookup and tokenization separately from model execution.
    let remounted = hanzo
        .mount_memory_bank(None, &bank_path)
        .map_err(anyhow::Error::msg)?
        .bank
        .context("missing remounted bank")?;
    ensure!(
        remounted.content_sha256 == bank.content_sha256,
        "memory bank changed during run"
    );
    let scope = RequestMemoryScope::namespaces([ns.as_str()]);
    let other = RequestMemoryScope::namespaces(["track5-unrelated"]);
    leaks += usize::from(
        !hanzo
            .query_authorized_memory_symbols(None, &other, &workload.retrieval_key, 1)
            .is_empty(),
    );
    for rep in 0..args.repetitions {
        let timer = Instant::now();
        let hit = hanzo
            .query_authorized_memory_symbols(None, &scope, &workload.retrieval_key, 8)
            .into_iter()
            .find(|h| {
                h.namespace == *ns && h.bank_id == bank.bank_id && h.key == workload.retrieval_key
            })
            .context("missing authorized retrieval key")?;
        ensure!(!hit.value.trim().is_empty(), "empty retrieved context");
        let mut ids = tokenizer
            .encode(format!("{}\n{}\n", hit.key, hit.value), false)
            .map_err(|e| anyhow::anyhow!("retrieval tokenization: {e}"))?
            .get_ids()
            .to_vec();
        ensure!(!ids.is_empty(), "no retrieved tokens");
        ids.extend_from_slice(&workload.prompt);
        evidence
            .retrieval_ms
            .push(timer.elapsed().as_secs_f64() * 1e3);
        admit(ids.len(), args.n_gen, 1, args.paged_ctxt_len)?;
        evidence.add(
            "retrieval_project",
            bench
                .run(
                    "retrieval_project",
                    &ids,
                    args.n_gen,
                    rep,
                    Some(PROJECTS[0]),
                    Some(ns),
                )
                .await?,
        );
    }
    unmount()?;
    evidence.resident_delta_bytes = hanzo
        .compressed_delta_resident_bytes(None)
        .await
        .context("no resident byte count")?;
    for sku in [STACK, NEXT, PERSONAL, CODER].into_iter().chain(PROJECTS) {
        ensure!(
            hanzo
                .unmount_compressed_delta_model(sku)
                .await
                .map_err(anyhow::Error::msg)?
                && !hanzo.is_model_loaded(sku)?,
            "failed to fully unmount {sku}"
        );
    }
    evidence.bytes_after_unmount = hanzo
        .compressed_delta_resident_bytes(None)
        .await
        .context("missing post-rollback bytes")?;
    evidence.add(
        "rollback",
        bench
            .run("rollback", &workload.prompt, args.n_gen, 0, None, None)
            .await?,
    );
    let after = hanzo
        .learning_identity(None)
        .await
        .map_err(anyhow::Error::msg)?;

    let all_single = SINGLE.into_iter().chain(PROJECTS.into_iter().skip(1));
    let references = &workload.reference_sha256;
    let mismatches = all_single
        .filter(|&k| {
            !evidence.matches(k, &references[k])
                || !evidence.matches(&format!("warm-{k}"), &references[k])
        })
        .count()
        + usize::from(!evidence.matches("background", &references[BASE]))
        + usize::from(!evidence.matches("frozen", &references[BASE]))
        + usize::from(!evidence.matches("base_ple", &references["base_ple"]))
        + usize::from(!evidence.matches("retrieval_project", &references["retrieval_project"]));
    for sku in PROJECTS {
        leaks += usize::from(!evidence.matches(sku, &references[sku]));
    }
    let unstable = evidence
        .runs
        .values()
        .filter(|v| v.iter().any(|r| r.output_sha256 != v[0].output_sha256))
        .count();
    evidence.check(
        "reference mismatches and unstable runs",
        "0",
        (mismatches + unstable) as f64,
        mismatches + unstable == 0,
    );
    let invalid = evidence
        .runs
        .values()
        .flatten()
        .chain(evidence.batches.iter().flat_map(|b| b.streams.values()))
        .filter(|r| !verify_rep(r) || r.cached_prompt_tokens > 0)
        .count();
    evidence.check(
        "contended, cached or incomplete samples",
        "0",
        invalid as f64,
        invalid == 0,
    );
    let base_tps = |name: &str| -> Result<f64> {
        let rows = &evidence.runs[name];
        let seconds = rows
            .iter()
            .map(|r| r.itl_ms.iter().sum::<f64>())
            .sum::<f64>()
            / 1e3;
        ensure!(
            seconds.is_finite() && seconds > 0.,
            "missing measured decode time"
        );
        Ok(((args.n_gen - 1) * rows.len()) as f64 / seconds)
    };
    let base = base_tps(BASE)?;
    let project = decode_overhead(base, base_tps(PROJECTS[0])?)?;
    let stack = decode_overhead(base, base_tps(STACK)?)?;
    evidence.check(
        "active project decode time overhead (%)",
        "<=5",
        project,
        project <= 5.,
    );
    evidence.check(
        "domain + project decode time overhead (%)",
        "<=10",
        stack,
        stack <= 10.,
    );
    let extra = loaded.loaded_models.len().saturating_sub(1);
    let shared = same_channel
        && single_engine(&before)
        && before == loaded
        && before == after
        && evidence.resident_delta_bytes > 0;
    evidence.check(
        "additional loaded engines and shared dispatch verification",
        "0",
        extra as f64,
        shared,
    );
    let overlapped = evidence
        .compilations
        .iter()
        .filter(|c| {
            c.rank > 0
                && c.edit_positions > 0
                && c.engine_compile_ms > 0.
                && c.finish_ms > c.start_ms
                && c.finish_ms - c.engine_compile_ms < c.earliest_last_token_ms
                && c.start_ms < c.earliest_last_token_ms
        })
        .count();
    evidence.check(
        "verified background compilation overlaps",
        "all",
        overlapped as f64,
        overlapped == args.repetitions,
    );
    for (per_token, metric) in [
        (true, "learning p95 inter-token degradation (%)"),
        (false, "learning p95 request degradation (%)"),
    ] {
        let delta = degradation(
            evidence.p95(BASE, per_token),
            evidence.p95("background", per_token),
        )?;
        evidence.check(metric, "<=10", delta, delta <= 10.);
    }
    let overlap = evidence
        .batches
        .iter()
        .map(|b| b.decode_overlap_lower_bound_ms)
        .fold(f64::INFINITY, f64::min);
    evidence.check(
        "minimum cross-project decode overlap (ms)",
        ">0",
        overlap,
        overlap > 0.,
    );
    evidence.check("cross-scope mismatches", "0", leaks as f64, leaks == 0);
    let rollback = evidence.matches("rollback", &references[BASE])
        && evidence.matches("post-correction", &old_answer)
        && evidence.matches("revision-restored", &old_hash)
        && evidence.bytes_after_unmount == 0;
    evidence.check(
        "rollback exact token hashes and no resident delta bytes",
        "exact",
        evidence.bytes_after_unmount as f64,
        rollback,
    );
    let mut minimum: f64 = 100.;
    let mut personalized = true;
    for label in [PROJECTS[0], STACK] {
        for rep in &evidence.runs[label] {
            minimum = minimum.min(rep.steady_state_graph_replay_pct);
            personalized &= replay_pass(
                rep.telemetry.decode_graph_replays,
                rep.telemetry.decode_graph_personalized_replays,
                rep.steady_state_graph_replay_pct,
                rep.generated_tokens,
                rep.telemetry.decode_graph_replays
                    + rep.telemetry.decode_graph_captures
                    + rep.telemetry.total_decode_fallbacks(),
            );
        }
    }
    evidence.check(
        "minimum personalized steady-state replay (%)",
        ">=99",
        minimum,
        personalized,
    );
    let passed = evidence.target_checks.iter().all(|c| c.passed);
    let receipt = serde_json::json!({
        "schema": "hanzo.track5.v2", "workload_sha256": format!("{:x}", Sha256::digest(&bytes)),
        "backend": hanzo_bench::measure::BACKEND, "device": format!("{:?}", device.location()),
        "seed": args.seed, "repetitions": args.repetitions, "n_gen": args.n_gen,
        "engine_revision": hanzo_engine::GIT_REVISION, "sampler": "greedy-top-k-1",
        "live_tokenizer_sha256": tokenizer_digest,
        "personalized_graphs_requested": std::env::var("HANZO_ZEN7_PERSONALIZED_GRAPHS").as_deref() == Ok("1"),
        "flash_attn": cfg!(feature = "flash-attn"), "cuda_full": cfg!(feature = "cuda-full"),
        "cudnn": cfg!(feature = "cudnn"),
        "paged_ctxt_len": args.paged_ctxt_len, "reference_sha256": references,
        "before": before, "with_adapters": loaded, "after": after,
        "evidence": evidence, "overall_passed": passed,
    });
    let f = std::fs::OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&args.json)?;
    serde_json::to_writer_pretty(f, &receipt)?;
    for check in &evidence.target_checks {
        println!(
            "{}  {} = {:.3} (target {})",
            if check.passed { "PASS" } else { "FAIL" },
            check.metric,
            check.measured,
            check.target
        );
    }
    ensure!(
        passed,
        "Track 5 qualification failed, inspect {}",
        args.json.display()
    );
    Ok(())
}
