#![allow(clippy::cast_possible_truncation)]

use hanzo_ml::{Result, Tensor};

/// Maximum head K dimension accepted by `VulkanStorage::gdn_step` in `hanzo-ml`.
#[cfg_attr(not(feature = "vulkan"), allow(dead_code))]
pub const VULKAN_GDN_STEP_MAX_K: usize = 256;
/// Maximum depthwise causal conv1d kernel size accepted by `VulkanStorage::gdn_conv1d_step`.
#[cfg_attr(not(feature = "vulkan"), allow(dead_code))]
pub const VULKAN_GDN_CONV_MAX_K: usize = 8;

/// Vulkan single-step gated delta rule recurrence (decode, seq_len==1).
///
/// Inputs (all contiguous f32, on the same Vulkan device):
///   q, k: [BH, K]  v: [BH, V]  g, beta: [BH]
///   state: [BH, K, V] (updated IN PLACE in VRAM; the caller's pool keeps it across tokens)
/// q must already be scaled by 1/sqrt(K), matching gated_delta_rule_recurrence and the CUDA wrapper.
///
/// Returns: output y [BH, V].
#[cfg(feature = "vulkan")]
pub fn gdn_step_vulkan(
    q: &Tensor,
    k: &Tensor,
    v: &Tensor,
    g: &Tensor,
    beta: &Tensor,
    state: &mut Tensor,
) -> Result<Tensor> {
    use hanzo_ml::{DType, Shape, Storage};

    let (bh, k_dim) = q.dims2()?;
    let (bh_v, v_dim) = v.dims2()?;
    if bh != bh_v {
        hanzo_ml::bail!("gdn_step_vulkan: batch*head mismatch q={bh} vs v={bh_v}");
    }
    if q.dtype() != DType::F32
        || k.dtype() != DType::F32
        || v.dtype() != DType::F32
        || g.dtype() != DType::F32
        || beta.dtype() != DType::F32
        || state.dtype() != DType::F32
    {
        hanzo_ml::bail!("gdn_step_vulkan: all inputs and state must be F32");
    }

    let q = q.contiguous()?;
    let k = k.contiguous()?;
    let v = v.contiguous()?;
    let g = g.contiguous()?;
    let beta = beta.contiguous()?;

    let out = {
        let (qs, ql) = q.storage_and_layout();
        let (ks, kl) = k.storage_and_layout();
        let (vs, vl) = v.storage_and_layout();
        let (gs, gl) = g.storage_and_layout();
        let (bs, bl) = beta.storage_and_layout();
        let (ss, sl) = state.storage_and_layout();

        let (
            Storage::Vulkan(qr),
            Storage::Vulkan(kr),
            Storage::Vulkan(vr),
            Storage::Vulkan(gr),
            Storage::Vulkan(br),
            Storage::Vulkan(sr),
        ) = (&*qs, &*ks, &*vs, &*gs, &*bs, &*ss)
        else {
            hanzo_ml::bail!("gdn_step_vulkan: expected Vulkan storage for all tensors");
        };

        qr.gdn_step(
            ql, kr, kl, vr, vl, gr, gl, br, bl, sr, sl, bh, k_dim, v_dim,
        )?
    };

    Ok(Tensor::from((
        Storage::Vulkan(out),
        Shape::from_dims(&[bh, v_dim]),
    )))
}

/// Vulkan single-step causal depthwise conv1d (decode, seq_len==1, batch==1).
///
/// Inputs (all contiguous f32, on the same Vulkan device):
///   conv_state: [conv_dim, k_size] (updated IN PLACE in VRAM)
///   x: [conv_dim]
///   weight: [conv_dim, k_size]
/// Returns: silu(conv) [conv_dim].
#[cfg(feature = "vulkan")]
pub fn gdn_conv1d_step_vulkan(
    conv_state: &mut Tensor,
    x: &Tensor,
    weight: &Tensor,
) -> Result<Tensor> {
    use hanzo_ml::{DType, Shape, Storage};

    let (conv_dim, k_size) = conv_state.dims2()?;
    if conv_state.dtype() != DType::F32
        || x.dtype() != DType::F32
        || weight.dtype() != DType::F32
    {
        hanzo_ml::bail!("gdn_conv1d_step_vulkan: conv_state, x, and weight must be F32");
    }

    let x = x.contiguous()?;
    let weight = weight.contiguous()?;

    let out = {
        let (ss, sl) = conv_state.storage_and_layout();
        let (xs, xl) = x.storage_and_layout();
        let (ws, wl) = weight.storage_and_layout();

        let (Storage::Vulkan(sr), Storage::Vulkan(xr), Storage::Vulkan(wr)) =
            (&*ss, &*xs, &*ws)
        else {
            hanzo_ml::bail!("gdn_conv1d_step_vulkan: expected Vulkan storage for all tensors");
        };

        sr.gdn_conv1d_step(sl, xr, xl, wr, wl, conv_dim, k_size)?
    };

    Ok(Tensor::from((
        Storage::Vulkan(out),
        Shape::from_dims(&[conv_dim]),
    )))
}

#[cfg(not(feature = "vulkan"))]
#[allow(unused)]
pub fn gdn_step_vulkan(
    _q: &Tensor,
    _k: &Tensor,
    _v: &Tensor,
    _g: &Tensor,
    _beta: &Tensor,
    _state: &mut Tensor,
) -> Result<Tensor> {
    hanzo_ml::bail!("gdn_step_vulkan requires the vulkan feature")
}

#[cfg(not(feature = "vulkan"))]
#[allow(unused)]
pub fn gdn_conv1d_step_vulkan(
    _conv_state: &mut Tensor,
    _x: &Tensor,
    _weight: &Tensor,
) -> Result<Tensor> {
    hanzo_ml::bail!("gdn_conv1d_step_vulkan requires the vulkan feature")
}
