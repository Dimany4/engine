//! Benchmark example for the `hanzo.poi.lowbit/v1` profile.
//!
//! Run with:
//!   cargo run --release -p hanzo-engine --example poi_lowbit_bench -- --iters 25
//!
//! Prints one JSON object with raw per-sample nanosecond timings and summaries.
//! No GPU/model is used; this measures the CPU reference prover, packed decode
//! and CPU verifier on the local host.

use float8::F8E4M3;
use hanzo_engine::poi_lowbit::{
    FieldMatrix, LowBitMatrix, LowBitPrepared, PackedFormat, LOWBIT_PROFILE_V1,
};
use std::hint::black_box;
use std::time::Instant;

const T: usize = 16;
const N: usize = 16;
const K: usize = 256;
const WARMUP: usize = 3;

fn main() {
    let mut iters = 25usize;
    let mut args = std::env::args().skip(1);
    while let Some(a) = args.next() {
        if a == "--iters" {
            if let Some(v) = args.next() {
                iters = v.parse().expect("--iters must be an integer");
            }
        }
    }
    assert!(iters > 0, "--iters must be positive");

    let mut rng = Rng::new(0x1350_0066_00a1);
    let a_bytes = random_packed(PackedFormat::Q8_0, T, K, &mut rng);
    let b_bytes = random_packed(PackedFormat::Q4_0, N, K, &mut rng);
    let a = LowBitMatrix::from_packed(PackedFormat::Q8_0, T, K, &a_bytes).unwrap();
    let b = LowBitMatrix::from_packed(PackedFormat::Q4_0, N, K, &b_bytes).unwrap();
    let seed = [0x42u8; 32];

    let prep = LowBitPrepared::prepare(&a, &b).unwrap();
    let c = prep.exact_product();
    assert!(prep.verify(&c, &seed, 2).unwrap(), "benchmark fixture must verify");
    assert_eq!(prep.eligibility().inner_dim, K);

    // Warm up caches / branch predictors before the recorded samples.
    for _ in 0..WARMUP {
        let _ = black_box(LowBitPrepared::prepare(&a, &b).unwrap());
        let _ = black_box(prep.exact_product());
        let _ = black_box(prep.verify(&c, &seed, 1).unwrap());
        let _ = black_box(prep.verify(&c, &seed, 2).unwrap());
        let _ = black_box(prep.verify(&c, &seed, 3).unwrap());
    }

    let mut prepare_ns = Vec::with_capacity(iters);
    let mut prover_ns = Vec::with_capacity(iters);
    let mut verify1_ns = Vec::with_capacity(iters);
    let mut verify2_ns = Vec::with_capacity(iters);
    let mut verify3_ns = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        let fresh = LowBitPrepared::prepare(black_box(&a), black_box(&b)).unwrap();
        let dt = t0.elapsed().as_nanos() as f64;
        black_box(fresh.eligibility().inner_dim);
        prepare_ns.push(dt);

        let t0 = Instant::now();
        let c_exact: FieldMatrix = black_box(prep.exact_product());
        let dt = t0.elapsed().as_nanos() as f64;
        black_box(c_exact.rows());
        prover_ns.push(dt);

        let t0 = Instant::now();
        let ok1 = prep.verify(black_box(&c), &seed, 1).unwrap();
        let dt = t0.elapsed().as_nanos() as f64;
        assert!(ok1);
        verify1_ns.push(dt);

        let t0 = Instant::now();
        let ok2 = prep.verify(black_box(&c), &seed, 2).unwrap();
        let dt = t0.elapsed().as_nanos() as f64;
        assert!(ok2);
        verify2_ns.push(dt);

        let t0 = Instant::now();
        let ok3 = prep.verify(black_box(&c), &seed, 3).unwrap();
        let dt = t0.elapsed().as_nanos() as f64;
        assert!(ok3);
        verify3_ns.push(dt);
    }

    let s_prepare = summarize(&prepare_ns);
    let s_prover = summarize(&prover_ns);
    let s_v1 = summarize(&verify1_ns);
    let s_v2 = summarize(&verify2_ns);
    let s_v3 = summarize(&verify3_ns);
    let per_extra = (s_v3.median_ns - s_v1.median_ns) / 2.0;

    let out = serde_json::json!({
        "profile": LOWBIT_PROFILE_V1.version,
        "shape": {"t": T, "n": N, "k": K, "a_format": "Q8_0", "b_format": "Q4_0"},
        "challenge_vectors": {"default": 2, "measured": [1, 2, 3]},
        "warmup": WARMUP,
        "iters": iters,
        "samples_ns": {
            "prepare": prepare_ns,
            "prover_exact_product": prover_ns,
            "verifier_k1": verify1_ns,
            "verifier_k2": verify2_ns,
            "verifier_k3": verify3_ns
        },
        "summary": {
            "prepare": s_prepare,
            "prover_exact_product": s_prover,
            "verifier_k1": s_v1,
            "verifier_k2": s_v2,
            "verifier_k3": s_v3
        },
        "challenge_overhead": {
            "per_extra_vector_ns_median_diff": per_extra,
            "seed_bytes": 32,
            "derived_vector_bytes_per_challenge": N * 8,
            "derived_vector_bytes_k2": 2 * N * 8,
            "field_ops_per_vector": T * K + N * K + T * N
        },
        "prover_ratio_verifier": {
            "prover_median_ns_over_verifier_k2_median_ns": s_prover.median_ns / s_v2.median_ns
        },
        "scope": "CPU reference prover, packed decode and CPU verifier only; no GPU, no model weights, no f32 rounding claim, matrix product only (not whole LLM response)."
    });
    println!("{}", serde_json::to_string_pretty(&out).unwrap());
}

#[derive(Clone, Copy)]
struct Summary {
    median_ns: f64,
    min_ns: f64,
    max_ns: f64,
    mean_ns: f64,
}

fn summarize(samples: &[f64]) -> Summary {
    let mut sorted = samples.to_vec();
    sorted.sort_by(|a, b| a.total_cmp(b));
    let n = sorted.len();
    let median = if n % 2 == 1 {
        sorted[n / 2]
    } else {
        (sorted[n / 2 - 1] + sorted[n / 2]) / 2.0
    };
    let mean = samples.iter().sum::<f64>() / n as f64;
    Summary { median_ns: median, min_ns: sorted[0], max_ns: sorted[n - 1], mean_ns: mean }
}

impl serde::Serialize for Summary {
    fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeStruct;
        let mut st = s.serialize_struct("Summary", 4)?;
        st.serialize_field("median_ns", &round3(self.median_ns))?;
        st.serialize_field("min_ns", &round3(self.min_ns))?;
        st.serialize_field("max_ns", &round3(self.max_ns))?;
        st.serialize_field("mean_ns", &round3(self.mean_ns))?;
        st.end()
    }
}

fn round3(x: f64) -> f64 {
    (x * 1000.0).round() / 1000.0
}

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }

    fn bytes(&mut self, n: usize) -> Vec<u8> {
        (0..n).map(|_| (self.next() >> 24) as u8).collect()
    }

    fn finite_f16_bits(&mut self) -> u16 {
        loop {
            let b = (self.next() & 0xffff) as u16;
            if (b & 0x7c00) != 0x7c00 {
                return b;
            }
        }
    }

    fn finite_f8_bits(&mut self) -> u8 {
        loop {
            let b = (self.next() & 0xff) as u8;
            if F8E4M3::from_bits(b).is_finite() {
                return b;
            }
        }
    }
}

fn random_packed(format: PackedFormat, rows: usize, cols: usize, rng: &mut Rng) -> Vec<u8> {
    let blocks = rows * (cols / 32);
    let mut out = Vec::with_capacity(blocks * format.block_bytes());
    for _ in 0..blocks {
        match format {
            PackedFormat::Q4_0 => {
                out.extend_from_slice(&rng.finite_f16_bits().to_le_bytes());
                out.extend_from_slice(&rng.bytes(16));
            }
            PackedFormat::Q8_0 => {
                out.extend_from_slice(&rng.finite_f16_bits().to_le_bytes());
                out.extend_from_slice(&rng.bytes(32));
            }
            PackedFormat::F8Q8 => {
                out.push(rng.finite_f8_bits());
                out.extend_from_slice(&rng.bytes(32));
            }
        }
    }
    out
}
