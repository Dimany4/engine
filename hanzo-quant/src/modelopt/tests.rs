//! A small MoE checkpoint through the whole path: convert, index, load.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

use float8::F8E4M3;
use half::bf16;
use hanzo_ml::{DType, Device};
use safetensors::tensor::{Dtype, TensorView};

use super::block::{dequantize_nvfp4, global_scale, quantize_nvfp4};
use super::convert::{
    convert_shard, table_amax, table_scale, verify_index_uniqueness, write_index,
    write_input_scales, InputScales,
};
use crate::{NVFP4Layer, QuantMethod, ShardedSafeTensors};

const E: usize = 4;
const H: usize = 64;
const I: usize = 32;
const L: &str = "model.language_model.layers.0";

fn weights(n: usize, seed: f32) -> Vec<bf16> {
    (0..n)
        .map(|i| {
            let x = (i as f32 * 0.6180339 + seed).sin() * (1.0 + (i % 29) as f32 / 7.0);
            bf16::from_f32(x * 0.05)
        })
        .collect()
}

fn bytes(v: &[bf16]) -> Vec<u8> {
    v.iter().flat_map(|x| x.to_le_bytes()).collect()
}

struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Self {
        let d = std::env::temp_dir().join(format!("modelopt-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&d).unwrap();
        Self(d)
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn scalar(shard: &safetensors::SafeTensors, name: &str) -> f32 {
    f32::from_le_bytes(shard.tensor(name).unwrap().data().try_into().unwrap())
}

#[test]
fn converted_shard_matches_the_block_math_and_loads() {
    let src = Dir::new("src");
    let dst = Dir::new("dst");

    let gate_up = weights(E * 2 * I * H, 0.3);
    let down = weights(E * H * I, 1.1);
    let table = weights(20 * 8, 2.7);
    let norm = weights(H, 4.0);
    let (gu, dn, tb, nm) = (bytes(&gate_up), bytes(&down), bytes(&table), bytes(&norm));
    fn view(shape: Vec<usize>, d: &[u8]) -> TensorView<'_> {
        TensorView::new(Dtype::BF16, shape, d).unwrap()
    }
    let tensors: HashMap<String, TensorView> = HashMap::from([
        (
            format!("{L}.mlp.experts.gate_up_proj"),
            view(vec![E, 2 * I, H], &gu),
        ),
        (
            format!("{L}.mlp.experts.down_proj"),
            view(vec![E, H, I], &dn),
        ),
        (
            format!("{L}.ple.ple_embedding.ngram_embedding.shard_0.weight"),
            view(vec![20, 8], &tb),
        ),
        (format!("{L}.input_layernorm.weight"), view(vec![H], &nm)),
    ]);
    // The recipe's names carry the `model.language_model.layers.` prefix; `L` does.
    let shard = src.0.join("model-00001-of-00001.safetensors");
    safetensors::serialize_to_file(tensors, None, &shard).unwrap();

    let amax = table_amax(&shard).unwrap();
    assert_eq!(
        amax,
        table.iter().fold(0f32, |a, x| a.max(x.to_f32().abs()))
    );
    let out = dst.0.join("model-00001-of-00001.safetensors");
    let names = convert_shard(&shard, &out, Some(table_scale(amax))).unwrap();
    // 2 + 1 projections x E experts x (weight, weight_scale, weight_scale_2), the table and its
    // scale, the norm.
    assert_eq!(names.len(), 3 * E * 3 + 2 + 1);

    write_index(&dst.0).unwrap();
    let scales = InputScales {
        gate_up: vec![0.25],
        down: vec![0.5],
    };
    write_input_scales(&dst.0, &scales).unwrap();

    // Bit-exact against the block math, expert by expert.
    let map = unsafe { memmap2::Mmap::map(&std::fs::File::open(&out).unwrap()).unwrap() };
    let st = safetensors::SafeTensors::deserialize(&map).unwrap();
    for e in 0..E {
        let w: Vec<f32> = gate_up[e * 2 * I * H..(e + 1) * 2 * I * H]
            .iter()
            .map(|x| x.to_f32())
            .collect();
        let global = global_scale(w.iter().fold(0f32, |a, x| a.max(x.abs())));
        for (i, p) in ["gate_proj", "up_proj"].iter().enumerate() {
            let (mut c, mut s) = (vec![], vec![]);
            quantize_nvfp4(&w[i * I * H..(i + 1) * I * H], global, &mut c, &mut s);
            let b = format!("{L}.mlp.experts.{e}.{p}");
            assert_eq!(st.tensor(&format!("{b}.weight")).unwrap().data(), c);
            assert_eq!(
                st.tensor(&format!("{b}.weight")).unwrap().shape(),
                [I, H / 2]
            );
            assert_eq!(st.tensor(&format!("{b}.weight_scale")).unwrap().data(), s);
            assert_eq!(
                st.tensor(&format!("{b}.weight_scale")).unwrap().dtype(),
                Dtype::F8_E4M3
            );
            assert_eq!(scalar(&st, &format!("{b}.weight_scale_2")), global);
        }
    }
    let t = st
        .tensor(&format!(
            "{L}.ple.ple_embedding.ngram_embedding.shard_0.weight"
        ))
        .unwrap();
    let ws = scalar(
        &st,
        &format!("{L}.ple.ple_embedding.ngram_embedding.weight_scale"),
    );
    assert_eq!(ws, amax / 448.0);
    for (q, x) in t.data().iter().zip(&table) {
        let y = F8E4M3::from_bits(*q).to_f32() * ws;
        assert!((y - x.to_f32()).abs() <= x.to_f32().abs() / 16.0 + ws * 2f32.powi(-9));
    }
    assert_eq!(
        st.tensor(&format!("{L}.input_layernorm.weight"))
            .unwrap()
            .data(),
        nm
    );

    // The engine's loader reads it: the stacked bank dequantizes to the same values, and the
    // activation scale is the one written.
    let paths = [out, dst.0.join("model-input-scales.safetensors")];
    let vb = unsafe {
        ShardedSafeTensors::sharded(&paths, DType::F32, &Device::Cpu, None, Arc::new(|_| true))
            .unwrap()
    };
    let experts = vb.pp(L).pp("mlp").pp("experts");
    let gate = NVFP4Layer::experts(
        experts.clone(),
        "gate_proj",
        &["up_proj"],
        E,
        I,
        H,
        DType::F32,
    )
    .unwrap();
    let got = gate
        .dequantize_w()
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    for e in 0..E {
        let b = format!("{L}.mlp.experts.{e}.gate_proj");
        let c = st.tensor(&format!("{b}.weight")).unwrap().data();
        let s = st.tensor(&format!("{b}.weight_scale")).unwrap().data();
        let want = dequantize_nvfp4(c, s, scalar(&st, &format!("{b}.weight_scale_2")));
        let diff = got[e * I * H..(e + 1) * I * H]
            .iter()
            .zip(&want)
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        // The loader multiplies the global scale after the block scale: one rounding apart.
        assert!(diff <= 1e-6, "expert {e}: max diff {diff}");
    }
    let scale_bytes = std::fs::read(&paths[1]).unwrap();
    let sc = safetensors::SafeTensors::deserialize(&scale_bytes).unwrap();
    let names = sc.names();
    assert_eq!(names.len(), 3 * E);
    for e in 0..E {
        assert_eq!(
            scalar(&sc, &format!("{L}.mlp.experts.{e}.gate_proj.input_scale")),
            0.25
        );
        assert_eq!(
            scalar(&sc, &format!("{L}.mlp.experts.{e}.up_proj.input_scale")),
            0.25
        );
        assert_eq!(
            scalar(&sc, &format!("{L}.mlp.experts.{e}.down_proj.input_scale")),
            0.5
        );
    }
}

#[test]
fn verify_index_uniqueness_rejects_duplicate_ngram_weight_scale() {
    let dir = Dir::new("dup-scale");
    let scale_name = format!("{L}.ple.ple_embedding.ngram_embedding.weight_scale");
    let s1 = dir.0.join("model-00001-of-00011.safetensors");
    let s6 = dir.0.join("model-00006-of-00011.safetensors");
    let scale_bytes = 0.25f32.to_le_bytes();
    let dense_bytes = 1.0f32.to_le_bytes();

    std::fs::write(
        &s1,
        safetensors::serialize(
            [(
                scale_name.as_str(),
                TensorView::new(Dtype::F32, vec![1], &scale_bytes).unwrap(),
            )],
            None,
        )
        .unwrap(),
    )
    .unwrap();
    std::fs::write(
        &s6,
        safetensors::serialize(
            [
                (
                    scale_name.as_str(),
                    TensorView::new(Dtype::F32, vec![1], &scale_bytes).unwrap(),
                ),
                (
                    "dense.weight",
                    TensorView::new(Dtype::F32, vec![1], &dense_bytes).unwrap(),
                ),
            ],
            None,
        )
        .unwrap(),
    )
    .unwrap();
    std::fs::write(
        dir.0.join("model.safetensors.index.json"),
        serde_json::to_vec(&serde_json::json!({
            "metadata": {"total_size": 8},
            "weight_map": {
                scale_name.as_str(): "model-00001-of-00011.safetensors",
                "dense.weight": "model-00006-of-00011.safetensors",
            }
        }))
        .unwrap(),
    )
    .unwrap();

    assert!(verify_index_uniqueness(&dir.0).is_err());

    // Rewrite shard 6 without the duplicate -> validator passes with exact count = 2.
    std::fs::write(
        &s6,
        safetensors::serialize(
            [(
                "dense.weight",
                TensorView::new(Dtype::F32, vec![1], &dense_bytes).unwrap(),
            )],
            None,
        )
        .unwrap(),
    )
    .unwrap();
    assert_eq!(verify_index_uniqueness(&dir.0).unwrap(), 2);
}
