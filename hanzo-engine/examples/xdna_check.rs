//! Correctness and speed of the `xdna` executor on this machine.
//!
//! `xdna_check MODEL_DIR REFERENCE.jsonl OUT.json [ROUNDS]`
//!
//! `MODEL_DIR` holds the checkpoint, `tokenizer.json` and one kernel directory
//! per arithmetic under `kernels/`, as `kernels/<target>-<arithmetic>`. Each
//! line of `REFERENCE.jsonl` has a `text` and its f32 `vector`. The program
//! writes `npu-manifest.toml` in `MODEL_DIR`.

use std::path::Path;
use std::time::Instant;

use anyhow::{Context, Result};
use hanzo_engine::npu::utils::cosine_similarity;
use hanzo_engine::npu::{
    build_model_from_dir, xdna_check_kernels, xdna_device, NpuEmbeddingModel, NPU_MANIFEST_FILE,
};
use serde::Deserialize;
use serde_json::{json, Value};

/// Largest f32 error, relative to the peak, that an exact kernel may show.
const EXACT_ERROR: f64 = 1e-4;
/// The same for block floating point, which rounds each operand block again.
const BLOCK_ERROR: f64 = 3e-2;
/// Lowest cosine against the f32 reference that passes.
const MIN_COSINE: f64 = 0.99;
const LONG_REPEATS: usize = 5;

#[derive(Deserialize)]
struct Reference {
    text: String,
    vector: Vec<f32>,
}

fn load(dir: &Path, executor: &str, numerics: &str, kernels: &str) -> Result<NpuEmbeddingModel> {
    let config: Value = serde_json::from_str(&std::fs::read_to_string(dir.join("config.json"))?)?;
    let mut manifest = format!(
        "model_id = \"xdna-check\"\ntokenizer_path = \"tokenizer.json\"\npooling = \"graph\"\n\
         executor = \"{executor}\"\nnumerics = \"{numerics}\"\nhidden_dim = {}\nmax_seq_len = 512\n",
        config["hidden_size"]
    );
    for batch in [1, 32] {
        manifest += &format!(
            "\n[[graphs]]\nbatch = {batch}\nseq = 512\ndtype = \"bf16\"\n\
             file_name = \"{kernels}\"\n"
        );
    }
    std::fs::write(dir.join(NPU_MANIFEST_FILE), manifest)?;
    build_model_from_dir(dir)
}

fn median(mut xs: Vec<f64>) -> f64 {
    xs.sort_by(f64::total_cmp);
    xs[xs.len() / 2]
}

fn timed<T>(f: impl FnOnce() -> Result<T>) -> Result<(f64, T)> {
    let start = Instant::now();
    let out = f()?;
    Ok((start.elapsed().as_secs_f64(), out))
}

/// Speed and vectors of one loaded model.
fn measure(
    model: &NpuEmbeddingModel,
    refs: &[Reference],
    long: &str,
    rounds: usize,
) -> Result<(Value, Vec<Vec<f32>>, Vec<f32>)> {
    let texts: Vec<&str> = refs.iter().map(|r| r.text.as_str()).collect();
    // The first calls fault in the weights.
    let vectors = model.embed_sentences(&texts)?;
    let long_vector = model.embed_sentence(long)?;
    let (mut single, mut batch, mut longs) = (Vec::new(), Vec::new(), Vec::new());
    let mut repeatable = true;
    for _ in 0..rounds {
        let (secs, _) = timed(|| {
            for text in &texts {
                model.embed_sentence(text)?;
            }
            Ok(())
        })?;
        single.push(texts.len() as f64 / secs);
        let (secs, again) = timed(|| model.embed_sentences(&texts))?;
        batch.push(texts.len() as f64 / secs);
        repeatable &= again == vectors;
        let (secs, _) = timed(|| {
            for _ in 0..LONG_REPEATS {
                repeatable &= model.embed_sentence(long)? == long_vector;
            }
            Ok(())
        })?;
        longs.push(LONG_REPEATS as f64 / secs);
    }
    let mut cosines = Vec::new();
    for (got, want) in vectors.iter().zip(refs) {
        cosines.push(cosine_similarity(got, &want.vector)?);
    }
    // How far any similarity between two texts moves.
    let mut drift = 0f64;
    for i in 0..refs.len() {
        for j in 0..i {
            let got = cosine_similarity(&vectors[i], &vectors[j])?;
            let want = cosine_similarity(&refs[i].vector, &refs[j].vector)?;
            drift = drift.max((got - want).abs());
        }
    }
    let report = json!({
        "single_texts_per_s": median(single),
        "batch32_texts_per_s": median(batch),
        "long_texts_per_s": median(longs),
        "min_cosine": cosines.iter().copied().fold(f64::INFINITY, f64::min),
        "mean_cosine": cosines.iter().sum::<f64>() / cosines.len() as f64,
        "max_similarity_shift": drift,
        "repeatable": repeatable,
    });
    Ok((report, vectors, long_vector))
}

fn main() -> Result<()> {
    let args: Vec<String> = std::env::args().collect();
    let [_, dir, reference, out, rest @ ..] = args.as_slice() else {
        anyhow::bail!("usage: xdna_check MODEL_DIR REFERENCE.jsonl OUT.json [ROUNDS]");
    };
    let rounds: usize = rest.first().map_or(Ok(5), |r| r.parse())?;
    anyhow::ensure!(rounds > 0, "ROUNDS must be positive");
    let dir = Path::new(dir);
    let refs = std::fs::read_to_string(reference)
        .with_context(|| format!("reading {reference}"))?
        .lines()
        .map(|l| Ok(serde_json::from_str(l)?))
        .collect::<Result<Vec<Reference>>>()?;
    anyhow::ensure!(refs.len() == 32, "expected 32 reference texts");
    let mut long = String::new();
    let tokenizer = hanzo_tokenizer::Tokenizer::from_file(dir.join("tokenizer.json"))
        .map_err(|e| anyhow::anyhow!("loading tokenizer.json: {e}"))?;
    let mut long_tokens = 0;
    for r in refs.iter().cycle() {
        let next = format!("{long} {}", r.text);
        let tokens = tokenizer
            .encode(&next)
            .map_err(|e| anyhow::anyhow!("tokenizing: {e}"))?
            .len();
        if tokens > 380 {
            break;
        }
        (long, long_tokens) = (next, tokens);
    }

    let (device, target) = xdna_device()?;
    println!("device: {device}, kernel target: {target:?}");
    let target = match std::env::var("HANZO_NPU_XDNA_TARGET") {
        Ok(t) => t,
        Err(_) => target
            .context("unrecognized NPU; set HANZO_NPU_XDNA_TARGET to npu or npu2")?
            .to_string(),
    };
    let mut pass = true;
    let mut report = json!({ "device": device, "target": target, "long_tokens": long_tokens });

    let cpu = load(dir, "xdna-cpu-reference", "cpu-f32", "none")?;
    let (cpu_report, _, cpu_long) = measure(&cpu, &refs, &long, rounds)?;
    drop(cpu);
    println!("cpu f32: {cpu_report}");
    pass &= cpu_report["min_cosine"].as_f64() > Some(0.99999);
    report["cpu_f32"] = cpu_report;

    let mut tried = 0;
    for arithmetic in ["bf16", "bfp16"] {
        let index = format!("kernels/{target}-{arithmetic}/kernels.json");
        if !dir.join(&index).exists() {
            continue;
        }
        tried += 1;
        // One arithmetic may fail without hiding the other's result.
        let result = (|| -> Result<Value> {
            let shapes = xdna_check_kernels(&dir.join(&index), 20)?;
            for s in &shapes {
                println!(
                    "{arithmetic} {}x{}x{}: error {:.2e}, npu {:.2} ms, with copies {:.2} ms, cpu {:.2} ms",
                    s.rows, s.inner, s.cols, s.max_error, s.npu_ms, s.total_ms, s.cpu_ms
                );
            }
            let limit = if arithmetic == "bf16" { EXACT_ERROR } else { BLOCK_ERROR };
            let shapes_ok = shapes.iter().all(|s| s.max_error <= limit);
            let (load_s, model) =
                timed(|| load(dir, "xdna", &format!("xdna-{arithmetic}"), &index))?;
            let (mut npu, _, npu_long) = measure(&model, &refs, &long, rounds)?;
            npu["long_cosine_to_cpu"] = json!(cosine_similarity(&npu_long, &cpu_long)?);
            npu["load_s"] = json!(load_s);
            let ok = shapes_ok
                && npu["min_cosine"].as_f64() >= Some(MIN_COSINE)
                && npu["long_cosine_to_cpu"].as_f64() >= Some(MIN_COSINE)
                && npu["repeatable"] == json!(true);
            npu["pass"] = json!(ok);
            npu["shapes"] = serde_json::to_value(&shapes)?;
            Ok(npu)
        })()
        .unwrap_or_else(|e| json!({ "pass": false, "error": format!("{e:#}") }));
        pass &= result["pass"] == json!(true);
        let mut brief = result.clone();
        if let Some(brief) = brief.as_object_mut() {
            brief.remove("shapes");
        }
        println!("npu {arithmetic}: {brief}");
        report[format!("npu_{arithmetic}")] = result;
    }
    pass &= tried > 0;
    report["pass"] = json!(pass);
    std::fs::write(out, serde_json::to_string_pretty(&report)? + "\n")?;
    println!("{}", if pass { "PASS" } else { "FAIL" });
    anyhow::ensure!(pass, "a check failed; see {out}");
    Ok(())
}
