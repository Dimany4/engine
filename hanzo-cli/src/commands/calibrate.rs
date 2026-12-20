//! `calibrate`: the activation scales of a model's routed experts, from a corpus.
//!
//! Runs the model's GGUF over `samples` windows of `length` tokens cut from the corpus, with the
//! expert tap on, and writes the layers' `input_scale`s (`hanzo-nvfp4 finish --scales`).

use std::path::PathBuf;

use anyhow::{bail, Context, Result};
use hanzo_ml::{DType, Device, Tensor};
use hanzo_quant::modelopt::tap;

pub struct CalibrateArgs {
    pub gguf: Vec<PathBuf>,
    pub tokenizer: PathBuf,
    pub corpus: PathBuf,
    pub out: PathBuf,
    pub samples: usize,
    pub length: usize,
}

pub fn run_calibrate(a: CalibrateArgs) -> Result<()> {
    let tok = tokenizers::Tokenizer::from_file(&a.tokenizer).map_err(anyhow::Error::msg)?;
    let text = std::fs::read_to_string(&a.corpus).context("corpus")?;
    let ids = tok
        .encode(text, false)
        .map_err(anyhow::Error::msg)?
        .get_ids()
        .to_vec();
    if ids.len() < a.samples * a.length {
        bail!(
            "corpus has {} tokens, {} x {} wanted",
            ids.len(),
            a.samples,
            a.length
        );
    }
    let device = Device::Cpu;
    let model = hanzo_engine::load_zen6_gguf_for_compile(&a.gguf, &device, DType::F32)?;
    let layers = model.num_layers();
    tap::start(layers);
    for (i, w) in ids.chunks_exact(a.length).take(a.samples).enumerate() {
        let x = Tensor::new(w, &device)?.unsqueeze(0)?;
        model.forward(&x, &[vec![]], &[0], vec![(w.len() - 1, 1)], None)?;
        model.reset_single_slot_cache()?;
        eprintln!("sample {}/{}", i + 1, a.samples);
    }
    let scales = tap::finish();
    std::fs::write(&a.out, serde_json::to_vec_pretty(&scales)?)?;
    Ok(())
}
