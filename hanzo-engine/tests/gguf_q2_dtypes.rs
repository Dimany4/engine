// zen6-nano GGUFs carry Q2_0 and PQ2_0 tensors. Releases before v1.7.108 failed
// them with "unknown dtype for tensor". This writes a GGUF holding one tensor of
// each dtype and reads it back through the GGUF reader, asserting the dtypes
// survive and the dequantized values stay finite and close to the source.

use hanzo_ml::quantized::{gguf_file, GgmlDType, QTensor};
use hanzo_ml::{Device, Tensor};

fn roundtrip(dtype: GgmlDType, cols: usize) {
    let dev = Device::Cpu;
    let n = 4 * cols;
    let data: Vec<f32> = (0..n).map(|i| ((i % 17) as f32 - 8.0) / 8.0).collect();
    let src = Tensor::from_vec(data.clone(), (4, cols), &dev).unwrap();
    let q = QTensor::quantize(&src, dtype).unwrap();
    let mut buf = std::io::Cursor::new(Vec::new());
    gguf_file::write(&mut buf, &[], &[("w", &q)]).unwrap();
    buf.set_position(0);
    let content = gguf_file::Content::read(&mut buf).unwrap();
    assert_eq!(content.tensor_infos["w"].ggml_dtype, dtype);
    let back = content.tensor(&mut buf, "w", &dev).unwrap();
    assert_eq!(back.dtype(), dtype);
    let out = back
        .dequantize(&dev)
        .unwrap()
        .flatten_all()
        .unwrap()
        .to_vec1::<f32>()
        .unwrap();
    assert_eq!(out.len(), n);
    assert!(out.iter().all(|v| v.is_finite()));
    let err = out
        .iter()
        .zip(&data)
        .map(|(a, b)| (a - b).abs())
        .fold(0f32, f32::max);
    assert!(err <= 1.0, "{dtype:?} max abs error {err}");
}

#[test]
fn q2_0_survives_a_gguf_roundtrip() {
    roundtrip(GgmlDType::Q2_0, 128);
}

#[test]
fn pq2_0_survives_a_gguf_roundtrip() {
    roundtrip(GgmlDType::PQ2_0, 128);
}
