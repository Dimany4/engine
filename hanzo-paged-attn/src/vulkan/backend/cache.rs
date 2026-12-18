//! Vulkan `copy_blocks` / `swap_blocks`: block-level KV cache movement for copy-on-write prefix
//! sharing and CPU<->GPU block swapping across Standard F32 and packed U32 paged caches.

use std::collections::HashMap;

use hanzo_ml::{IndexOp, Result, Tensor};

/// Replicate source KV-cache blocks into destination block indices in place on the device.
pub fn copy_blocks(
    key_caches: Vec<&mut Tensor>,
    value_caches: Vec<&mut Tensor>,
    block_mapping: &HashMap<usize, Vec<usize>>,
) -> Result<()> {
    if block_mapping.is_empty() || key_caches.is_empty() {
        return Ok(());
    }
    if key_caches.len() != value_caches.len() {
        hanzo_ml::bail!(
            "vulkan copy_blocks: key_caches ({}) and value_caches ({}) length mismatch",
            key_caches.len(),
            value_caches.len()
        );
    }

    for (key_cache, value_cache) in key_caches.into_iter().zip(value_caches.into_iter()) {
        if !key_cache.device().same_device(value_cache.device()) {
            hanzo_ml::bail!(
                "vulkan copy_blocks: key and value caches on different devices ({:?} vs {:?})",
                key_cache.device(),
                value_cache.device()
            );
        }
        for (&src_block, dst_blocks) in block_mapping {
            if dst_blocks.is_empty() {
                continue;
            }
            let k_src = key_cache.narrow(0, src_block, 1)?.copy()?;
            let v_src = value_cache.narrow(0, src_block, 1)?.copy()?;
            for &dst_block in dst_blocks {
                if dst_block == src_block {
                    continue;
                }
                key_cache.slice_set(&k_src, 0, dst_block)?;
                value_cache.slice_set(&v_src, 0, dst_block)?;
            }
        }
    }
    Ok(())
}

/// # Safety
/// Copies physical KV blocks from `src` to `dst` according to `block_mapping` (supports CPU<->GPU
/// block swapping when `src` and `dst` reside on different devices).
pub unsafe fn swap_blocks(
    src: Tensor,
    dst: &Tensor,
    block_mapping: HashMap<usize, usize>,
) -> Result<()> {
    let dst_dev = dst.device();
    for (src_block, dst_block) in block_mapping {
        let block = src.narrow(0, src_block, 1)?;
        let block = if block.device().same_device(dst_dev) {
            block.copy()?
        } else {
            block.contiguous()?.to_device(dst_dev)?
        };
        dst.slice_set(&block, 0, dst_block)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use hanzo_ml::Device;

    #[test]
    fn copy_blocks_replicates_src_into_all_dst_blocks() -> Result<()> {
        let dev = Device::Cpu;
        let mut kc = Tensor::from_vec(
            vec![1f32, 2.0, 3.0, 4.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            (3, 2, 2),
            &dev,
        )?;
        let mut vc = Tensor::from_vec(
            vec![
                10f32, 20.0, 30.0, 40.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            ],
            (3, 2, 2),
            &dev,
        )?;
        let mut mapping = HashMap::new();
        mapping.insert(0usize, vec![1usize, 2usize]);

        copy_blocks(vec![&mut kc], vec![&mut vc], &mapping)?;
        assert_eq!(
            kc.flatten_all()?.to_vec1::<f32>()?,
            vec![1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0]
        );
        assert_eq!(
            vc.flatten_all()?.to_vec1::<f32>()?,
            vec![10.0, 20.0, 30.0, 40.0, 10.0, 20.0, 30.0, 40.0, 10.0, 20.0, 30.0, 40.0]
        );
        Ok(())
    }
}
