// Vulkan copy_blocks / swap_blocks: block-level KV cache movement for copy-on-write prefix
// sharing and CPU<->GPU block swapping across both Standard F32 and Int8 U32 paged caches.

use std::collections::HashMap;

use hanzo_ml::{Result, Tensor};

pub fn copy_blocks(
    key_caches: Vec<&mut Tensor>,
    value_caches: Vec<&mut Tensor>,
    block_mapping: &HashMap<usize, Vec<usize>>,
) -> Result<()> {
    for (k_cache, v_cache) in key_caches.into_iter().zip(value_caches.into_iter()) {
        for (&src_block, dst_blocks) in block_mapping {
            if dst_blocks.is_empty() {
                continue;
            }
            let src_k = k_cache.narrow(0, src_block, 1)?.copy()?;
            let src_v = v_cache.narrow(0, src_block, 1)?.copy()?;
            for &dst_block in dst_blocks {
                if dst_block == src_block {
                    continue;
                }
                k_cache.slice_set(&src_k, 0, dst_block)?;
                v_cache.slice_set(&src_v, 0, dst_block)?;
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
