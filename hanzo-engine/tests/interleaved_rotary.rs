//! Check the interleaved engine path with grouped queries, nonzero position
//! offsets and multiple independent streams. No model download is required.
use hanzo_engine::layers::RotaryEmbedding;
use hanzo_ml::{DType, Device, Result, Tensor};

const D: usize = 64;
const BASE: f32 = 10_000.0;

fn values(b: usize, heads: usize, time: usize, offset: usize) -> Vec<f32> {
    (0..b * heads * time * D)
        .map(|i| ((i * 37 + offset) % 131) as f32 / 65.0 - 1.0)
        .collect()
}

fn verify(
    dev: &Device,
    got: &Tensor,
    src: &[f32],
    heads: usize,
    time: usize,
    offsets: &[usize],
) -> Result<()> {
    let batch = src.len() / (heads * time * D);
    assert!(got.device().same_device(dev));
    assert_eq!(got.dims4()?, (batch, heads, time, D));
    let flat = got.flatten_all()?.to_vec1::<f32>()?;
    for (pair, y) in flat.chunks_exact(2).enumerate() {
        let i = 2 * pair;
        let b = i / (heads * time * D);
        let position = offsets[b % offsets.len()] + i / D % time;
        let theta = position as f32 * BASE.powf(-((i % D) as f32) / D as f32);
        let (sin, cos) = theta.sin_cos();
        let x0 = src[i] * cos - src[i + 1] * sin;
        let x1 = src[i] * sin + src[i + 1] * cos;
        assert!(
            (y[0] - x0).abs() < 5e-5 && (y[1] - x1).abs() < 5e-5,
            "mismatch at b={b} position={position} pair={pair} got {y:?} expected {x0}, {x1}"
        );
    }
    Ok(())
}

fn exercise(dev: &Device) -> Result<()> {
    let rope = RotaryEmbedding::new(BASE, D, 256, dev, false, DType::F32)?;
    for (batch, time, offsets) in [
        (3, 1, &[7, 0, 22][..]),
        (3, 5, &[4, 4, 4][..]),
        (3, 128, &[23, 7, 0][..]),
        (3, 128, &[5][..]),
    ] {
        let qv = values(batch, 4, time, 11);
        let kv = values(batch, 2, time, 41);
        let q = Tensor::from_vec(qv.clone(), (batch, 4, time, D), dev)?;
        let k = Tensor::from_vec(kv.clone(), (batch, 2, time, D), dev)?;
        let (qo, ko) = rope.forward(&q, &k, offsets)?;
        verify(dev, &qo, &qv, 4, time, offsets)?;
        verify(dev, &ko, &kv, 2, time, offsets)?;
        verify(dev, &rope.forward_q(&q, offsets)?, &qv, 4, time, offsets)?;
    }
    Ok(())
}

#[test]
fn cpu_grouped_decode_and_prefill() -> Result<()> {
    exercise(&Device::Cpu)
}

#[test]
fn cpu_rejects_a_partial_list_of_streams() -> Result<()> {
    let dev = &Device::Cpu;
    let rope = RotaryEmbedding::new(BASE, D, 32, dev, false, DType::F32)?;
    let q = Tensor::zeros((3, 4, 1, D), DType::F32, dev)?;
    let k = Tensor::zeros((3, 2, 1, D), DType::F32, dev)?;
    assert!(rope.forward(&q, &k, &[1, 2]).is_err());
    assert!(rope.forward_q(&q, &[1, 2]).is_err());
    assert!(rope.forward(&q, &k.narrow(0, 0, 2)?, &[1]).is_err());
    assert!(rope.forward(&q, &k, &[2, 2]).is_err());
    assert!(rope.forward(&q, &k, &[]).is_err());
    assert!(rope.forward_q(&q, &[usize::MAX]).is_err());
    assert!(rope.forward(&q, &k, &[1, 2, 32]).is_err());
    assert!(rope.forward(&q, &k, &[31, 31, 31]).is_ok());
    Ok(())
}

#[test]
fn cpu_batched_rotation_matches_single_streams() -> Result<()> {
    let dev = &Device::Cpu;
    for neox in [true, false] {
        let rope = RotaryEmbedding::new(BASE, D, 32, dev, neox, DType::F32)?;
        for dtype in [DType::F32, DType::F16, DType::BF16] {
            let input = Tensor::from_vec(values(3, 4, 5, 11), (3, 5, 4, D), dev)?
                .to_dtype(dtype)?
                .transpose(1, 2)?;
            let k = input.narrow(1, 0, 2)?;
            for offsets in [&[3usize, 7, 1][..], &[1, 1, 1][..], &[2][..]] {
                let (q_out, k_out) = rope.forward(&input, &k, offsets)?;
                let q_only = rope.forward_q(&input, offsets)?;
                for b in 0..3 {
                    let q1 = input.narrow(0, b, 1)?;
                    let k1 = k.narrow(0, b, 1)?;
                    let off = offsets[b % offsets.len()];
                    let (expected_q, expected_k) = rope.forward(&q1, &k1, &[off])?;
                    for (got, expected) in [
                        (&q_out, &expected_q),
                        (&q_only, &expected_q),
                        (&k_out, &expected_k),
                    ] {
                        assert_eq!(got.dtype(), dtype);
                        assert_eq!(
                            got.narrow(0, b, 1)?
                                .to_dtype(DType::F32)?
                                .flatten_all()?
                                .to_vec1::<f32>()?,
                            expected
                                .to_dtype(DType::F32)?
                                .flatten_all()?
                                .to_vec1::<f32>()?,
                            "mismatch for stream {b} at {off}, neox={neox}"
                        );
                    }
                }
            }
        }
    }
    Ok(())
}

#[cfg(feature = "vulkan")]
#[test]
#[ignore = "requires a physical Vulkan GPU"]
fn vulkan_grouped_decode_and_prefill() -> Result<()> {
    use hanzo_engine::VulkanDeviceType;
    let dev = Device::new_vulkan(0)?;
    let info = hanzo_engine::vulkan_device_info(&dev).expect("Vulkan identity");
    eprintln!("{}", info.format_banner());
    assert!(matches!(
        info.device_type,
        VulkanDeviceType::IntegratedGpu | VulkanDeviceType::DiscreteGpu
    ));
    exercise(&dev)
}

#[cfg(feature = "rocm")]
#[test]
#[ignore = "requires a physical ROCm GPU"]
fn rocm_grouped_decode_and_prefill() -> Result<()> {
    let dev = Device::new_rocm(0)?;
    let info = hanzo_engine::rocm_device_info(&dev).expect("ROCm identity");
    eprintln!("{}", info.format_banner());
    assert!(info.gcn_arch_name.starts_with("gfx"));
    exercise(&dev)
}

// Includes position selection, both rotations, and output materialization.
// For matched before/after timings, use the same profile, machine and thread count.
#[test]
#[ignore = "opt-in CPU timing, never selects a GPU"]
fn bench_cpu_positions() -> Result<()> {
    use std::hint::black_box;
    use std::time::Instant;

    let dev = &Device::Cpu;
    let rope = RotaryEmbedding::new(BASE, D, 256, dev, false, DType::F32)?;
    for (batch, time, shared, reps) in [
        (1, 1, true, 1000),
        (24, 1, true, 500),
        (24, 1, false, 500),
        (3, 128, false, 20),
    ] {
        let offsets = (0..batch)
            .map(|i| if shared { 5 } else { i * 3 + 1 })
            .collect::<Vec<_>>();
        let qv = values(batch, 4, time, 11);
        let kv = values(batch, 2, time, 41);
        let q = Tensor::from_vec(qv.clone(), (batch, 4, time, D), dev)?;
        let k = Tensor::from_vec(kv.clone(), (batch, 2, time, D), dev)?;
        let (qo, ko) = rope.forward(&q, &k, &offsets)?;
        verify(dev, &qo, &qv, 4, time, &offsets)?;
        verify(dev, &ko, &kv, 2, time, &offsets)?;
        // Reproduce the prior F32 implementation in the same process. Create
        // the tables outside the measured sections, as in the model.
        use hanzo_ml::IndexOp;
        use hanzo_nn::rotary_emb::rope_i;
        let (cos, sin) = rope.get_cos_sin()?;
        let split = || -> Result<(Tensor, Tensor)> {
            if offsets.len() == 1 {
                let cos = cos.narrow(0, offsets[0], time)?;
                let sin = sin.narrow(0, offsets[0], time)?;
                return Ok((
                    rope_i(&q.contiguous()?, &cos, &sin)?,
                    rope_i(&k.contiguous()?, &cos, &sin)?,
                ));
            }
            let (mut qs, mut ks) = (Vec::new(), Vec::new());
            for (i, &offset) in offsets.iter().enumerate() {
                let cos = cos.narrow(0, offset, time)?;
                let sin = sin.narrow(0, offset, time)?;
                qs.push(rope_i(&q.i(i)?.unsqueeze(0)?.contiguous()?, &cos, &sin)?);
                ks.push(rope_i(&k.i(i)?.unsqueeze(0)?.contiguous()?, &cos, &sin)?);
            }
            Ok((Tensor::cat(&qs, 0)?, Tensor::cat(&ks, 0)?))
        };
        let (sq, sk) = split()?;
        for (old, new) in [(sq, qo), (sk, ko)] {
            assert_eq!(old.dims(), new.dims());
            assert_eq!(
                old.flatten_all()?.to_vec1::<f32>()?,
                new.flatten_all()?.to_vec1::<f32>()?
            );
        }
        let mut samples = [[0u128; 10]; 2];
        for i in 0..10 {
            for side in [i % 2, (i + 1) % 2] {
                let begin = Instant::now();
                for _ in 0..reps {
                    black_box(if side == 0 {
                        split()?
                    } else {
                        rope.forward(&q, &k, &offsets)?
                    });
                }
                samples[side][i] = begin.elapsed().as_nanos() / reps;
            }
        }
        println!(
            "batch={batch} time={time} shared={shared} split_ns={:?} batched_ns={:?}",
            samples[0], samples[1]
        );
    }
    Ok(())
}
