//! Pre-registered acceptance tests for the `hanzo.poi.lowbit/v1` profile.
//!
//! Run with:
//!   cargo test -p hanzo-engine --test poi_lowbit -- --nocapture

use float8::F8E4M3;
use hanzo_engine::poi::P;
use hanzo_engine::poi_lowbit::{
    soundness_error_bits, verify_lowbit_product, FieldMatrix, LowBitError, LowBitMatrix,
    LowBitPrepared, PackedFormat, LOWBIT_PROFILE_V1,
};
use hanzo_ml::quantized::{GgmlDType, QTensor};
use hanzo_ml::{Device, Tensor};
use hanzo_quant::{F8Q8Linear, QuantMethod};

const PAIRS: [(PackedFormat, PackedFormat); 3] = [
    (PackedFormat::Q8_0, PackedFormat::Q4_0),
    (PackedFormat::Q8_0, PackedFormat::Q8_0),
    (PackedFormat::Q8_0, PackedFormat::F8Q8),
];

struct Rng(u64);

impl Rng {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    fn next(&mut self) -> u64 {
        // xorshift64*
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

fn random_product(i: usize, rng: &mut Rng) -> (LowBitMatrix, LowBitMatrix) {
    let (af, bf) = PAIRS[i % PAIRS.len()];
    let t = 1 + (i % 4);
    let n = 1 + ((i / 4) % 4);
    let blocks = 1 + (i % 3);
    let k = blocks * 32;
    let a = LowBitMatrix::from_packed(af, t, k, &random_packed(af, t, k, rng)).unwrap();
    let b = LowBitMatrix::from_packed(bf, n, k, &random_packed(bf, n, k, rng)).unwrap();
    (a, b)
}

fn add_one(v: u64) -> u64 {
    if v + 1 >= P { 0 } else { v + 1 }
}

fn sub_one(v: u64) -> u64 {
    if v == 0 { P - 1 } else { v - 1 }
}

#[test]
fn test_profile_and_eligibility_record() {
    let prof = LOWBIT_PROFILE_V1;
    assert_eq!(prof.version, "hanzo.poi.lowbit/v1");
    assert_eq!(prof.field_modulus, (1u64 << 61) - 1);
    assert_eq!(prof.field_characteristic_exponent, 61);
    assert_eq!(prof.block_elems, 32);
    assert_eq!(prof.eligible_format_pairs, &PAIRS);
    assert!(prof.accepted_semantics.contains("NOT the f32"));
    assert!(prof.scope_limit.contains("whole LLM response"));
    assert!(prof.soundness_bound.contains("2^-122"));
    assert_eq!(soundness_error_bits(1), Some(61));
    assert_eq!(soundness_error_bits(2), Some(122));
    assert_eq!(soundness_error_bits(0), None);
    assert_eq!(soundness_error_bits(9), None);

    let mut rng = Rng::new(0x1350_0066);
    let (a, b) = random_product(0, &mut rng);
    let prep = LowBitPrepared::prepare(&a, &b).unwrap();
    let rec = prep.eligibility();
    assert_eq!(rec.profile_version, prof.version);
    assert_eq!(rec.field_modulus, P);
    assert_eq!(rec.a_format, PackedFormat::Q8_0);
    assert_eq!(rec.b_format, PackedFormat::Q4_0);
    assert_eq!(rec.inner_dim, 32);
    assert_eq!(rec.default_challenge_vectors, 2);
    assert_eq!(rec.soundness_exponent_bits, 122);
    assert!(rec.accepted_semantics.contains("F_p"));
    assert_eq!(F8E4M3::MAX.to_f32(), 416.0);
    assert_eq!(416, 32 * 13);
}

#[test]
fn test_ineligible_inputs_fail_closed() {
    let mut rng = Rng::new(0xbadf00d);
    let good = random_packed(PackedFormat::Q8_0, 1, 32, &mut rng);
    assert_eq!(
        LowBitMatrix::from_packed(PackedFormat::Q8_0, 1, 30, &good).unwrap_err(),
        LowBitError::MisalignedColumns { cols: 30 }
    );
    assert!(matches!(
        LowBitMatrix::from_packed(PackedFormat::Q8_0, 1, 32, &good[..33]).unwrap_err(),
        LowBitError::LengthMismatch { expected: 34, got: 33 }
    ));
    assert!(matches!(
        LowBitMatrix::from_packed(PackedFormat::Q8_0, 0, 32, &[]).unwrap_err(),
        LowBitError::ZeroDimension
    ));

    let mut inf = good.clone();
    inf[0..2].copy_from_slice(&0x7c00u16.to_le_bytes());
    assert!(matches!(
        LowBitMatrix::from_packed(PackedFormat::Q8_0, 1, 32, &inf).unwrap_err(),
        LowBitError::NonFiniteScale { row: 0, block: 0 }
    ));
    let mut nan = good.clone();
    nan[0..2].copy_from_slice(&0x7e00u16.to_le_bytes());
    assert!(matches!(
        LowBitMatrix::from_packed(PackedFormat::Q4_0, 1, 32, &nan[..18]).unwrap_err(),
        LowBitError::NonFiniteScale { row: 0, block: 0 }
    ));

    let mut f8 = random_packed(PackedFormat::F8Q8, 1, 32, &mut rng);
    for bad in [0x7eu8, 0x7fu8, 0xfeu8, 0xffu8] {
        f8[0] = bad;
        assert!(matches!(
            LowBitMatrix::from_packed(PackedFormat::F8Q8, 1, 32, &f8).unwrap_err(),
            LowBitError::NonFiniteScale { row: 0, block: 0 }
        ));
    }

    let a_q8 = LowBitMatrix::from_packed(PackedFormat::Q8_0, 2, 32, &random_packed(PackedFormat::Q8_0, 2, 32, &mut rng)).unwrap();
    let b_q4 = LowBitMatrix::from_packed(PackedFormat::Q4_0, 3, 32, &random_packed(PackedFormat::Q4_0, 3, 32, &mut rng)).unwrap();
    let a_q4 = LowBitMatrix::from_packed(PackedFormat::Q4_0, 2, 32, &random_packed(PackedFormat::Q4_0, 2, 32, &mut rng)).unwrap();
    assert!(matches!(
        LowBitPrepared::prepare(&a_q4, &b_q4).unwrap_err(),
        LowBitError::ProfileIneligible(_)
    ));
    let b_bad_shape = LowBitMatrix::from_packed(PackedFormat::Q4_0, 3, 64, &random_packed(PackedFormat::Q4_0, 3, 64, &mut rng)).unwrap();
    assert!(matches!(
        LowBitPrepared::prepare(&a_q8, &b_bad_shape).unwrap_err(),
        LowBitError::ShapeMismatch(_)
    ));

    let prep = LowBitPrepared::prepare(&a_q8, &b_q4).unwrap();
    let c = prep.exact_product();
    assert!(matches!(
        prep.verify(&c, b"seed", 0).unwrap_err(),
        LowBitError::ProfileIneligible(_)
    ));
    assert!(matches!(
        prep.verify(&c, b"seed", 9).unwrap_err(),
        LowBitError::ProfileIneligible(_)
    ));
    let wrong = FieldMatrix::new(3, 2, vec![0; 6]).unwrap();
    assert!(matches!(
        prep.verify(&wrong, b"seed", 2).unwrap_err(),
        LowBitError::ShapeMismatch(_)
    ));
    assert!(matches!(
        FieldMatrix::new(1, 1, vec![P]).unwrap_err(),
        LowBitError::InvalidFieldValue { row: 0, col: 0 }
    ));
}

#[test]
fn test_verify_1000_correct_products() {
    let mut rng = Rng::new(0x1350_0066_1000);
    let mut counts = [0usize; 3];
    for i in 0..1000usize {
        let (a, b) = random_product(i, &mut rng);
        let prep = LowBitPrepared::prepare(&a, &b).unwrap();
        let c = prep.exact_product();
        let seed = format!("hanzo.poi.lowbit/v1/correct/{i}");
        assert!(
            prep.verify(&c, seed.as_bytes(), 2).unwrap(),
            "correct product {i} ({:?} x {:?}) must verify",
            prep.eligibility().a_format,
            prep.eligibility().b_format
        );
        counts[i % PAIRS.len()] += 1;
    }
    assert_eq!(counts, [334, 333, 333]);
    println!("poi_lowbit: verified 1000/1000 correct packed products; formats={counts:?}; challenge_vectors=2; soundness_bits=122");
}

#[test]
fn test_detect_corrupted_results() {
    let mut rng = Rng::new(0x1350_0066_c0de);
    let mut detected = 0usize;
    for i in 0..1000usize {
        let (a, b) = random_product(i, &mut rng);
        let prep = LowBitPrepared::prepare(&a, &b).unwrap();
        let good = prep.exact_product();
        let (rows, cols) = prep.output_shape();
        let seed = format!("hanzo.poi.lowbit/v1/corrupt/{i}");
        assert!(prep.verify(&good, seed.as_bytes(), 2).unwrap());

        let mut bad = good.clone();
        let r = (rng.next() as usize) % rows;
        let c = (rng.next() as usize) % cols;
        if i % 11 == 0 {
            // Whole-row corruption (sparse linear-dependency probe).
            for j in 0..cols {
                let v = bad.get(r, j);
                bad.set(r, j, add_one(v)).unwrap();
            }
        } else {
            let old = bad.get(r, c);
            bad.set(r, c, if i % 3 == 0 { add_one(old) } else if i % 3 == 1 { sub_one(old) } else { P - 1 - old }).unwrap();
        }
        assert_ne!(bad, good, "corruption {i} must change the output");
        let ok = prep.verify(&bad, seed.as_bytes(), 2).unwrap();
        assert!(!ok, "corrupted product {i} must be detected");
        detected += 1;
    }
    assert_eq!(detected, 1000);
    println!("poi_lowbit: detected 1000/1000 deliberately corrupted packed products; challenge_vectors=2; theoretical miss <= 2^-122");
}

#[test]
fn test_exact_integer_semantics_and_fractional_rejection() {
    // Integer-valued packed blocks: d=1.0 (f16 0x3C00) and F8Q8 d=MAX -> 1.
    let f16_one = 0x3c00u16.to_le_bytes();
    let mut a_bytes = Vec::new();
    for row in 0..2i32 {
        for block in 0..2i32 {
            a_bytes.extend_from_slice(&f16_one);
            for j in 0..32i32 {
                let q = ((row * 7 + block * 3 + j * 3) % 21) - 10; // [-10, 10]
                a_bytes.push(q as i8 as u8);
            }
        }
    }
    let a = LowBitMatrix::from_packed(PackedFormat::Q8_0, 2, 64, &a_bytes).unwrap();

    let mut b_bytes = Vec::new();
    for row in 0..3i32 {
        for block in 0..2i32 {
            b_bytes.extend_from_slice(&f16_one);
            for j in 0..16i32 {
                let lo = (((row * 5 + block * 3 + j * 2) % 16) - 8) + 8;
                let hi = (((row * 3 + block * 7 + j * 7) % 16) - 8) + 8;
                b_bytes.push((lo as u8 & 0x0f) | ((hi as u8 & 0x0f) << 4));
            }
        }
    }
    let b = LowBitMatrix::from_packed(PackedFormat::Q4_0, 3, 64, &b_bytes).unwrap();
    assert!(a.all_entries_integral() && b.all_entries_integral());

    let prep = LowBitPrepared::prepare(&a, &b).unwrap();
    let c = prep.exact_product();
    // Independent exact integer multiplication.
    for i in 0..2 {
        for j in 0..3 {
            let mut acc = 0i64;
            for x in 0..64 {
                let a_block = i * 2 + x / 32;
                let a_off = a_block * 34;
                let qa = a_bytes[a_off + 2 + (x % 32)] as i8 as i64;
                let b_block = j * 2 + x / 32;
                let b_off = b_block * 18;
                let pos = x % 32;
                let byte = b_bytes[b_off + 2 + if pos < 16 { pos } else { pos - 16 }];
                let qb = if pos < 16 { (byte & 0x0f) as i64 - 8 } else { (byte >> 4) as i64 - 8 };
                acc += qa * qb;
            }
            let field_int = if acc >= 0 { acc as u64 } else { P - ((-acc) as u64) };
            assert_eq!(c.get(i, j), field_int, "exact integer product at ({i},{j})");
        }
    }
    assert!(prep.verify(&c, b"integer-profile-seed", 2).unwrap());

    // F8Q8 with d=F8E4M3::MAX has dq_d=1.0 exactly: also integer-valued.
    let max_bits = F8E4M3::MAX.to_bits();
    let mut f8_bytes = Vec::new();
    for _ in 0..2 {
        f8_bytes.push(max_bits);
        for j in -16..16i8 {
            f8_bytes.push(j as u8);
        }
    }
    let f8 = LowBitMatrix::from_packed(PackedFormat::F8Q8, 2, 32, &f8_bytes).unwrap();
    assert!(f8.all_entries_integral());
    let f8_fields = f8.decode_field().unwrap();
    assert_eq!(f8_fields[15], P - 1); // q=-1
    assert_eq!(f8_fields[16], 0); // q=0
    assert_eq!(f8_fields[17], 1); // q=1
    assert_eq!(f8_fields[0], P - 16); // q=-16

    // A fractional scale makes the operand not integer-valued.
    let mut frac = b_bytes.clone();
    frac[0..2].copy_from_slice(&0x3e00u16.to_le_bytes()); // f16 1.5
    let frac_m = LowBitMatrix::from_packed(PackedFormat::Q4_0, 3, 64, &frac).unwrap();
    assert!(!frac_m.all_entries_integral());

    let _ = verify_lowbit_product(&a, &b, &c, b"integer-profile-seed", 2).unwrap();
}

#[test]
fn test_conformance_with_existing_packed_kernels() {
    let rows = 3usize;
    let cols = 64usize;
    let mut rng = Rng::new(0x1350_0066_aaaa);
    let data: Vec<f32> = (0..rows * cols)
        .map(|_| ((rng.next() % 4001) as f32 - 2000.0) / 997.0)
        .collect();
    let tensor = Tensor::from_slice(&data, (rows, cols), &Device::Cpu).unwrap();

    for dtype in [GgmlDType::Q4_0, GgmlDType::Q8_0] {
        let qt = QTensor::quantize(&tensor, dtype).unwrap();
        let bytes = qt.data().unwrap();
        let format = match dtype {
            GgmlDType::Q4_0 => PackedFormat::Q4_0,
            GgmlDType::Q8_0 => PackedFormat::Q8_0,
            _ => unreachable!(),
        };
        let matrix = LowBitMatrix::from_packed(format, rows, cols, &bytes[..]).unwrap();
        let ours = matrix.to_f32_vec();
        let theirs: Vec<f32> = qt
            .dequantize(&Device::Cpu)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1::<f32>()
            .unwrap();
        assert_eq!(ours.len(), theirs.len());
        for (i, (a, b)) in ours.iter().zip(theirs.iter()).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "dequant mismatch at {i} for {format:?}");
        }
    }

    let lin = F8Q8Linear::from_weight(&tensor, None).unwrap();
    let f8_bytes = lin.packed_bytes();
    let f8_matrix = LowBitMatrix::from_packed(PackedFormat::F8Q8, rows, cols, f8_bytes).unwrap();
    let ours = f8_matrix.to_f32_vec();
    let theirs: Vec<f32> = lin
        .dequantize_w()
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    assert_eq!(ours.len(), theirs.len());
    for (i, (a, b)) in ours.iter().zip(theirs.iter()).enumerate() {
        assert_eq!(a.to_bits(), b.to_bits(), "F8Q8 dequant mismatch at {i}");
    }

    // The same packed bytes can be bound and verified as an eligible product.
    let q8 = QTensor::quantize(&tensor, GgmlDType::Q8_0).unwrap();
    let a_bytes = q8.data().unwrap();
    let a = LowBitMatrix::from_packed(PackedFormat::Q8_0, rows, cols, &a_bytes[..]).unwrap();
    let weight = Tensor::from_slice(&data[..rows * cols], (rows, cols), &Device::Cpu).unwrap();
    let w_q4 = QTensor::quantize(&weight, GgmlDType::Q4_0).unwrap();
    let b_bytes = w_q4.data().unwrap();
    let b = LowBitMatrix::from_packed(PackedFormat::Q4_0, rows, cols, &b_bytes[..]).unwrap();
    let prep = LowBitPrepared::prepare(&a, &b).unwrap();
    let c = prep.exact_product();
    assert!(prep.verify(&c, b"conformance-seed", 2).unwrap());
}
