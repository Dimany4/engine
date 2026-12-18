use std::{collections::HashMap, sync::Arc};

use hanzo_ml::cuda_backend::cudarc::driver::{sys, CudaStream};
use hanzo_ml::{DType, Device, DeviceLocation, Tensor, Var};

use crate::models::qsa;
use crate::pipeline::text_models_inputs_processor::{
    PagedAttentionInputMetadata, QsaDecodeGraphMetadata,
};

// Captured forwards copy outputs into pre-allocated `Var`s and drop capture-local buffers
// before `cuStreamEndCapture`, so no unfreed graph allocations remain for auto-free on launch.
const CUDA_GRAPH_INSTANTIATE_FLAGS: u64 = 0;
pub(crate) const CUDA_DECODE_GRAPH_CACHE_CAPACITY: usize = 32;

pub(crate) struct CudaGraphHandle {
    graph: sys::CUgraph,
    exec: sys::CUgraphExec,
    stream: Arc<CudaStream>,
}

unsafe impl Send for CudaGraphHandle {}

impl Drop for CudaGraphHandle {
    fn drop(&mut self) {
        let _ = self.stream.synchronize();
        let _ = self.stream.context().bind_to_thread();
        if !self.exec.is_null() {
            let _ = unsafe { sys::cuGraphExecDestroy(self.exec) };
            self.exec = std::ptr::null_mut();
        }
        if !self.graph.is_null() {
            let _ = unsafe { sys::cuGraphDestroy(self.graph) };
            self.graph = std::ptr::null_mut();
        }
    }
}

impl CudaGraphHandle {
    pub(crate) fn end_capture(stream: &Arc<CudaStream>) -> hanzo_ml::Result<Option<Self>> {
        let mut graph = std::ptr::null_mut();
        let result = unsafe { sys::cuStreamEndCapture(stream.cu_stream(), &mut graph) };
        if result != sys::CUresult::CUDA_SUCCESS {
            return Err(hanzo_ml::Error::msg(format!("{result:?}"))
                .context("CUDA graph stream end capture failed"));
        }
        if graph.is_null() {
            return Ok(None);
        }

        let mut exec = std::ptr::null_mut();
        let result = unsafe {
            sys::cuGraphInstantiateWithFlags(&mut exec, graph, CUDA_GRAPH_INSTANTIATE_FLAGS)
        };
        if result != sys::CUresult::CUDA_SUCCESS {
            let _ = unsafe { sys::cuGraphDestroy(graph) };
            return Err(hanzo_ml::Error::msg(format!("{result:?}"))
                .context("CUDA graph instantiate failed"));
        }

        Ok(Some(Self {
            graph,
            exec,
            stream: stream.clone(),
        }))
    }

    pub(crate) fn upload(&self) -> hanzo_ml::Result<()> {
        let result = unsafe { sys::cuGraphUpload(self.exec, self.stream.cu_stream()) };
        if result != sys::CUresult::CUDA_SUCCESS {
            return Err(
                hanzo_ml::Error::msg(format!("{result:?}")).context("CUDA graph upload failed")
            );
        }
        let _ = self.stream.context().check_err();
        Ok(())
    }

    pub(crate) fn launch(&self) -> hanzo_ml::Result<()> {
        let result = unsafe { sys::cuGraphLaunch(self.exec, self.stream.cu_stream()) };
        if result != sys::CUresult::CUDA_SUCCESS {
            return Err(
                hanzo_ml::Error::msg(format!("{result:?}")).context("CUDA graph launch failed")
            );
        }
        let _ = self.stream.context().check_err();
        Ok(())
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct CudaDecodeGraphKey {
    device: DeviceLocation,
    input_shape: Vec<usize>,
    input_dtype: DType,
    max_context_len: Option<usize>,
    full_max_context_len: Option<usize>,
    recurrent_slot: Option<usize>,
    recurrent_pool_gen: u64,
    overlay_rev: u32,
    passes: usize,
    personalization_sig: u64,
    personalization_gen: u64,
    qsa_mode: Option<qsa::DecodeGraphMode>,
    tensors: Vec<CudaGraphTensorKey>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
struct CudaGraphTensorKey {
    name: &'static str,
    location: DeviceLocation,
    shape: Vec<usize>,
    dtype: DType,
}

type CudaGraphVarMap = HashMap<DeviceLocation, Var>;

struct QsaDecodeGraphBuffers {
    cfg: qsa::Config,
    mode: qsa::DecodeGraphMode,
    step_words: CudaGraphVarMap,
    ends: Option<HashMap<DeviceLocation, Tensor>>,
    flashinfer_table_u32: Option<CudaGraphVarMap>,
    flashinfer_table_len: usize,
}

pub(crate) struct CudaDecodeGraphMetadataBuffers {
    slot_mappings: CudaGraphVarMap,
    block_tables: Option<CudaGraphVarMap>,
    context_lens: Option<CudaGraphVarMap>,
    full_block_tables: Option<CudaGraphVarMap>,
    full_context_lens: Option<CudaGraphVarMap>,
    paged_kv_indptr: Option<CudaGraphVarMap>,
    paged_kv_indices: Option<CudaGraphVarMap>,
    paged_kv_last_page_len: Option<CudaGraphVarMap>,
    full_paged_kv_indptr: Option<CudaGraphVarMap>,
    full_paged_kv_indices: Option<CudaGraphVarMap>,
    full_paged_kv_last_page_len: Option<CudaGraphVarMap>,
    paged_kv_request_indices: Option<CudaGraphVarMap>,
    paged_kv_tile_indices: Option<CudaGraphVarMap>,
    paged_kv_o_indptr: Option<CudaGraphVarMap>,
    paged_kv_chunk_size: Option<CudaGraphVarMap>,
    paged_kv_block_valid_mask: Option<CudaGraphVarMap>,
    full_paged_kv_request_indices: Option<CudaGraphVarMap>,
    full_paged_kv_tile_indices: Option<CudaGraphVarMap>,
    full_paged_kv_o_indptr: Option<CudaGraphVarMap>,
    full_paged_kv_chunk_size: Option<CudaGraphVarMap>,
    full_paged_kv_block_valid_mask: Option<CudaGraphVarMap>,
    rope_positions: CudaGraphVarMap,
    qsa: Option<QsaDecodeGraphBuffers>,
    block_table_signature: Option<Vec<u64>>,
    full_block_table_signature: Option<Vec<u64>>,
}

impl CudaDecodeGraphKey {
    pub(crate) fn new(
        input_ids: &Tensor,
        metadata: &PagedAttentionInputMetadata,
        block_size: usize,
    ) -> hanzo_ml::Result<Self> {
        let mut tensors = Vec::new();
        push_graph_tensor_keys("slot_mappings", Some(&metadata.slot_mappings), &mut tensors);
        push_graph_tensor_keys("block_tables", metadata.block_tables.as_ref(), &mut tensors);
        push_graph_tensor_keys("context_lens", metadata.context_lens.as_ref(), &mut tensors);
        push_graph_tensor_keys(
            "full_block_tables",
            metadata.full_block_tables.as_ref(),
            &mut tensors,
        );
        push_graph_tensor_keys(
            "full_context_lens",
            metadata.full_context_lens.as_ref(),
            &mut tensors,
        );
        push_graph_tensor_keys(
            "paged_kv_indptr",
            metadata.paged_kv_indptr.as_ref(),
            &mut tensors,
        );
        push_graph_tensor_keys(
            "paged_kv_indices",
            metadata.paged_kv_indices.as_ref(),
            &mut tensors,
        );
        push_graph_tensor_keys(
            "paged_kv_last_page_len",
            metadata.paged_kv_last_page_len.as_ref(),
            &mut tensors,
        );
        push_graph_tensor_keys(
            "full_paged_kv_indptr",
            metadata.full_paged_kv_indptr.as_ref(),
            &mut tensors,
        );
        push_graph_tensor_keys(
            "full_paged_kv_indices",
            metadata.full_paged_kv_indices.as_ref(),
            &mut tensors,
        );
        push_graph_tensor_keys(
            "full_paged_kv_last_page_len",
            metadata.full_paged_kv_last_page_len.as_ref(),
            &mut tensors,
        );
        push_graph_tensor_keys(
            "paged_kv_request_indices",
            metadata.paged_kv_request_indices.as_ref(),
            &mut tensors,
        );
        push_graph_tensor_keys(
            "paged_kv_tile_indices",
            metadata.paged_kv_tile_indices.as_ref(),
            &mut tensors,
        );
        push_graph_tensor_keys(
            "paged_kv_o_indptr",
            metadata.paged_kv_o_indptr.as_ref(),
            &mut tensors,
        );
        push_graph_tensor_keys(
            "paged_kv_chunk_size",
            metadata.paged_kv_chunk_size.as_ref(),
            &mut tensors,
        );
        push_graph_tensor_keys(
            "paged_kv_block_valid_mask",
            metadata.paged_kv_block_valid_mask.as_ref(),
            &mut tensors,
        );
        push_graph_tensor_keys(
            "full_paged_kv_request_indices",
            metadata.full_paged_kv_request_indices.as_ref(),
            &mut tensors,
        );
        push_graph_tensor_keys(
            "full_paged_kv_tile_indices",
            metadata.full_paged_kv_tile_indices.as_ref(),
            &mut tensors,
        );
        push_graph_tensor_keys(
            "full_paged_kv_o_indptr",
            metadata.full_paged_kv_o_indptr.as_ref(),
            &mut tensors,
        );
        push_graph_tensor_keys(
            "full_paged_kv_chunk_size",
            metadata.full_paged_kv_chunk_size.as_ref(),
            &mut tensors,
        );
        push_graph_tensor_keys(
            "full_paged_kv_block_valid_mask",
            metadata.full_paged_kv_block_valid_mask.as_ref(),
            &mut tensors,
        );
        tensors.sort_by(|a, b| {
            a.name.cmp(b.name).then_with(|| {
                device_location_sort_key(&a.location).cmp(&device_location_sort_key(&b.location))
            })
        });

        Ok(Self {
            device: input_ids.device().location(),
            input_shape: input_ids.dims().to_vec(),
            input_dtype: input_ids.dtype(),
            max_context_len: bucket_context_len(metadata.block_tables.as_ref(), block_size),
            full_max_context_len: bucket_context_len(
                metadata.full_block_tables.as_ref(),
                block_size,
            ),
            recurrent_slot: None,
            recurrent_pool_gen: 0,
            overlay_rev: 0,
            passes: 1,
            personalization_sig: 0,
            personalization_gen: 0,
            qsa_mode: None,
            tensors,
        })
    }

    pub(crate) fn with_recurrent_slot(mut self, recurrent_slot: Option<usize>) -> Self {
        self.recurrent_slot = recurrent_slot;
        self
    }

    pub(crate) fn with_recurrent_pool_gen(mut self, recurrent_pool_gen: u64) -> Self {
        self.recurrent_pool_gen = recurrent_pool_gen;
        self
    }

    pub(crate) fn recurrent_pool_gen(&self) -> u64 {
        self.recurrent_pool_gen
    }

    pub(crate) fn with_overlay_rev(mut self, overlay_rev: u32) -> Self {
        self.overlay_rev = overlay_rev;
        self
    }

    pub(crate) fn with_passes(mut self, passes: usize) -> Self {
        self.passes = passes;
        self
    }

    pub(crate) fn with_personalization(
        mut self,
        personalization_sig: u64,
        personalization_gen: u64,
    ) -> Self {
        self.personalization_sig = personalization_sig;
        self.personalization_gen = personalization_gen;
        self
    }

    pub(crate) fn personalization_gen(&self) -> u64 {
        self.personalization_gen
    }

    pub(crate) fn with_qsa_mode(
        mut self,
        qsa_cfg: Option<qsa::Config>,
        seqlen_offsets: &[usize],
        metadata: &PagedAttentionInputMetadata,
        block_size: usize,
    ) -> Self {
        self.qsa_mode = match (qsa_cfg, seqlen_offsets) {
            (Some(cfg), &[offset]) => {
                let table_blocks = qsa_table_blocks_from_metadata(metadata);
                Some(qsa::DecodeGraphMode::for_step(
                    cfg,
                    offset,
                    table_blocks,
                    block_size,
                ))
            }
            _ => None,
        };
        self
    }
}

impl CudaDecodeGraphMetadataBuffers {
    pub(crate) fn new(
        metadata: &PagedAttentionInputMetadata,
        seqlen_offsets: &[usize],
        block_size: usize,
    ) -> hanzo_ml::Result<(Self, PagedAttentionInputMetadata)> {
        Self::new_with_qsa(metadata, seqlen_offsets, block_size, None)
    }

    pub(crate) fn new_with_qsa(
        metadata: &PagedAttentionInputMetadata,
        seqlen_offsets: &[usize],
        block_size: usize,
        qsa_cfg: Option<qsa::Config>,
    ) -> hanzo_ml::Result<(Self, PagedAttentionInputMetadata)> {
        let slot_mappings = var_map_from_tensor_map(&metadata.slot_mappings)?;
        let rope_positions = rope_positions_var_map(&metadata.slot_mappings, seqlen_offsets)?;
        let block_tables = option_var_map_from_tensor_map(metadata.block_tables.as_ref())?;
        let full_block_tables =
            option_var_map_from_tensor_map(metadata.full_block_tables.as_ref())?;
        let qsa = match (qsa_cfg, seqlen_offsets) {
            (Some(cfg), &[offset]) => {
                let table_blocks = qsa_table_blocks_from_metadata(metadata);
                let mode = qsa::DecodeGraphMode::for_step(cfg, offset, table_blocks, block_size);
                let step_words = qsa_step_words_var_map(&metadata.slot_mappings, cfg, offset)?;
                let ends = mode
                    .cap_groups()
                    .map(|cap_groups| qsa_ends_tensor_map(&metadata.slot_mappings, cfg, cap_groups))
                    .transpose()?;
                let need_fi_table = full_block_tables.is_none() && block_tables.is_none();
                let flashinfer_table_u32 = if need_fi_table && table_blocks > 0 {
                    Some(flashinfer_qsa_table_var_map(
                        &metadata.slot_mappings,
                        metadata,
                        table_blocks,
                    )?)
                } else {
                    None
                };
                Some(QsaDecodeGraphBuffers {
                    cfg,
                    mode,
                    step_words,
                    ends,
                    flashinfer_table_u32,
                    flashinfer_table_len: table_blocks,
                })
            }
            _ => None,
        };
        let buffers = Self {
            slot_mappings,
            block_tables,
            context_lens: option_var_map_from_tensor_map(metadata.context_lens.as_ref())?,
            full_block_tables,
            full_context_lens: option_var_map_from_tensor_map(metadata.full_context_lens.as_ref())?,
            paged_kv_indptr: option_var_map_from_tensor_map(metadata.paged_kv_indptr.as_ref())?,
            paged_kv_indices: option_var_map_from_tensor_map(metadata.paged_kv_indices.as_ref())?,
            paged_kv_last_page_len: option_var_map_from_tensor_map(
                metadata.paged_kv_last_page_len.as_ref(),
            )?,
            full_paged_kv_indptr: option_var_map_from_tensor_map(
                metadata.full_paged_kv_indptr.as_ref(),
            )?,
            full_paged_kv_indices: option_var_map_from_tensor_map(
                metadata.full_paged_kv_indices.as_ref(),
            )?,
            full_paged_kv_last_page_len: option_var_map_from_tensor_map(
                metadata.full_paged_kv_last_page_len.as_ref(),
            )?,
            paged_kv_request_indices: option_var_map_from_tensor_map(
                metadata.paged_kv_request_indices.as_ref(),
            )?,
            paged_kv_tile_indices: option_var_map_from_tensor_map(
                metadata.paged_kv_tile_indices.as_ref(),
            )?,
            paged_kv_o_indptr: option_var_map_from_tensor_map(metadata.paged_kv_o_indptr.as_ref())?,
            paged_kv_chunk_size: option_var_map_from_tensor_map(
                metadata.paged_kv_chunk_size.as_ref(),
            )?,
            paged_kv_block_valid_mask: option_var_map_from_tensor_map(
                metadata.paged_kv_block_valid_mask.as_ref(),
            )?,
            full_paged_kv_request_indices: option_var_map_from_tensor_map(
                metadata.full_paged_kv_request_indices.as_ref(),
            )?,
            full_paged_kv_tile_indices: option_var_map_from_tensor_map(
                metadata.full_paged_kv_tile_indices.as_ref(),
            )?,
            full_paged_kv_o_indptr: option_var_map_from_tensor_map(
                metadata.full_paged_kv_o_indptr.as_ref(),
            )?,
            full_paged_kv_chunk_size: option_var_map_from_tensor_map(
                metadata.full_paged_kv_chunk_size.as_ref(),
            )?,
            full_paged_kv_block_valid_mask: option_var_map_from_tensor_map(
                metadata.full_paged_kv_block_valid_mask.as_ref(),
            )?,
            rope_positions,
            qsa,
            block_table_signature: metadata.block_table_signature.clone(),
            full_block_table_signature: metadata.full_block_table_signature.clone(),
        };
        let metadata = buffers.metadata_from(metadata, block_size)?;
        Ok((buffers, metadata))
    }

    pub(crate) fn copy_from(
        &mut self,
        metadata: &PagedAttentionInputMetadata,
        seqlen_offsets: &[usize],
    ) -> hanzo_ml::Result<()> {
        let block_tables_changed =
            signature_changed(&self.block_table_signature, &metadata.block_table_signature);
        let full_block_tables_changed = signature_changed(
            &self.full_block_table_signature,
            &metadata.full_block_table_signature,
        );

        copy_var_map(
            &self.slot_mappings,
            &metadata.slot_mappings,
            "slot_mappings",
        )?;
        copy_option_var_map(
            &self.context_lens,
            metadata.context_lens.as_ref(),
            "context_lens",
        )?;
        copy_option_var_map(
            &self.full_context_lens,
            metadata.full_context_lens.as_ref(),
            "full_context_lens",
        )?;
        copy_option_var_map(
            &self.paged_kv_last_page_len,
            metadata.paged_kv_last_page_len.as_ref(),
            "paged_kv_last_page_len",
        )?;
        copy_option_var_map(
            &self.full_paged_kv_last_page_len,
            metadata.full_paged_kv_last_page_len.as_ref(),
            "full_paged_kv_last_page_len",
        )?;
        if block_tables_changed {
            copy_option_var_map(
                &self.block_tables,
                metadata.block_tables.as_ref(),
                "block_tables",
            )?;
            copy_option_var_map(
                &self.paged_kv_indptr,
                metadata.paged_kv_indptr.as_ref(),
                "paged_kv_indptr",
            )?;
            copy_option_var_map(
                &self.paged_kv_indices,
                metadata.paged_kv_indices.as_ref(),
                "paged_kv_indices",
            )?;
            copy_option_var_map(
                &self.paged_kv_request_indices,
                metadata.paged_kv_request_indices.as_ref(),
                "paged_kv_request_indices",
            )?;
            copy_option_var_map(
                &self.paged_kv_tile_indices,
                metadata.paged_kv_tile_indices.as_ref(),
                "paged_kv_tile_indices",
            )?;
            copy_option_var_map(
                &self.paged_kv_o_indptr,
                metadata.paged_kv_o_indptr.as_ref(),
                "paged_kv_o_indptr",
            )?;
            copy_option_var_map(
                &self.paged_kv_chunk_size,
                metadata.paged_kv_chunk_size.as_ref(),
                "paged_kv_chunk_size",
            )?;
            copy_option_var_map(
                &self.paged_kv_block_valid_mask,
                metadata.paged_kv_block_valid_mask.as_ref(),
                "paged_kv_block_valid_mask",
            )?;
            self.block_table_signature = metadata.block_table_signature.clone();
        }
        if full_block_tables_changed {
            copy_option_var_map(
                &self.full_block_tables,
                metadata.full_block_tables.as_ref(),
                "full_block_tables",
            )?;
            copy_option_var_map(
                &self.full_paged_kv_indptr,
                metadata.full_paged_kv_indptr.as_ref(),
                "full_paged_kv_indptr",
            )?;
            copy_option_var_map(
                &self.full_paged_kv_indices,
                metadata.full_paged_kv_indices.as_ref(),
                "full_paged_kv_indices",
            )?;
            copy_option_var_map(
                &self.full_paged_kv_request_indices,
                metadata.full_paged_kv_request_indices.as_ref(),
                "full_paged_kv_request_indices",
            )?;
            copy_option_var_map(
                &self.full_paged_kv_tile_indices,
                metadata.full_paged_kv_tile_indices.as_ref(),
                "full_paged_kv_tile_indices",
            )?;
            copy_option_var_map(
                &self.full_paged_kv_o_indptr,
                metadata.full_paged_kv_o_indptr.as_ref(),
                "full_paged_kv_o_indptr",
            )?;
            copy_option_var_map(
                &self.full_paged_kv_chunk_size,
                metadata.full_paged_kv_chunk_size.as_ref(),
                "full_paged_kv_chunk_size",
            )?;
            copy_option_var_map(
                &self.full_paged_kv_block_valid_mask,
                metadata.full_paged_kv_block_valid_mask.as_ref(),
                "full_paged_kv_block_valid_mask",
            )?;
            self.full_block_table_signature = metadata.full_block_table_signature.clone();
        }
        copy_rope_positions(&self.rope_positions, seqlen_offsets)?;
        if let (Some(qsa), &[offset]) = (&self.qsa, seqlen_offsets) {
            if qsa.mode.closes_group() || qsa.mode.sparse_out_width(qsa.cfg).is_some() {
                copy_qsa_step_words(&qsa.step_words, qsa.cfg, offset)?;
            }
            if let Some(fi_table) = &qsa.flashinfer_table_u32 {
                if block_tables_changed || full_block_tables_changed {
                    copy_flashinfer_qsa_table(fi_table, metadata, qsa.flashinfer_table_len)?;
                }
            }
        }
        Ok(())
    }

    fn metadata_from(
        &self,
        metadata: &PagedAttentionInputMetadata,
        block_size: usize,
    ) -> hanzo_ml::Result<PagedAttentionInputMetadata> {
        let qsa_decode_graph = match &self.qsa {
            Some(qsa) => {
                let block_table = if let Some(bt) = self
                    .full_block_tables
                    .as_ref()
                    .or(self.block_tables.as_ref())
                {
                    flatten_1d_tensor_map_from_var_map(bt)?
                } else if let Some(fi) = &qsa.flashinfer_table_u32 {
                    tensor_map_from_var_map(fi)
                } else {
                    HashMap::new()
                };
                Some(QsaDecodeGraphMetadata {
                    closes_group: qsa.mode.closes_group(),
                    sparse_out_width: qsa.mode.sparse_out_width(qsa.cfg),
                    block_table,
                    step_words: tensor_map_from_var_map(&qsa.step_words),
                    ends: qsa.ends.clone(),
                })
            }
            None => None,
        };
        Ok(PagedAttentionInputMetadata {
            block_tables: option_tensor_map_from_var_map(&self.block_tables),
            context_lens: option_tensor_map_from_var_map(&self.context_lens),
            block_size: metadata.block_size,
            paged_context_lens_cpu: metadata.paged_context_lens_cpu.clone(),
            full_paged_context_lens_cpu: metadata.full_paged_context_lens_cpu.clone(),
            slot_mappings: tensor_map_from_var_map(&self.slot_mappings),
            max_context_len: bucket_context_len_from_vars(&self.block_tables, block_size),
            full_block_tables: option_tensor_map_from_var_map(&self.full_block_tables),
            full_context_lens: option_tensor_map_from_var_map(&self.full_context_lens),
            full_max_context_len: bucket_context_len_from_vars(&self.full_block_tables, block_size),
            is_first_prompt_chunk: metadata.is_first_prompt_chunk,
            disable_cuda_graphs: metadata.disable_cuda_graphs,
            paged_kv_indptr: option_tensor_map_from_var_map(&self.paged_kv_indptr),
            paged_kv_indices: option_tensor_map_from_var_map(&self.paged_kv_indices),
            paged_kv_last_page_len: option_tensor_map_from_var_map(&self.paged_kv_last_page_len),
            full_paged_kv_indptr: option_tensor_map_from_var_map(&self.full_paged_kv_indptr),
            full_paged_kv_indices: option_tensor_map_from_var_map(&self.full_paged_kv_indices),
            full_paged_kv_last_page_len: option_tensor_map_from_var_map(
                &self.full_paged_kv_last_page_len,
            ),
            paged_kv_q_indptr: metadata.paged_kv_q_indptr.clone(),
            paged_kv_qo_tile_indices: metadata.paged_kv_qo_tile_indices.clone(),
            paged_kv_request_indices: option_tensor_map_from_var_map(
                &self.paged_kv_request_indices,
            ),
            paged_kv_tile_indices: option_tensor_map_from_var_map(&self.paged_kv_tile_indices),
            paged_kv_o_indptr: option_tensor_map_from_var_map(&self.paged_kv_o_indptr),
            paged_kv_chunk_size: option_tensor_map_from_var_map(&self.paged_kv_chunk_size),
            paged_kv_block_valid_mask: option_tensor_map_from_var_map(
                &self.paged_kv_block_valid_mask,
            ),
            block_table_signature: self.block_table_signature.clone(),
            full_paged_kv_q_indptr: metadata.full_paged_kv_q_indptr.clone(),
            full_paged_kv_qo_tile_indices: metadata.full_paged_kv_qo_tile_indices.clone(),
            full_paged_kv_request_indices: option_tensor_map_from_var_map(
                &self.full_paged_kv_request_indices,
            ),
            full_paged_kv_tile_indices: option_tensor_map_from_var_map(
                &self.full_paged_kv_tile_indices,
            ),
            full_paged_kv_o_indptr: option_tensor_map_from_var_map(&self.full_paged_kv_o_indptr),
            full_paged_kv_chunk_size: option_tensor_map_from_var_map(
                &self.full_paged_kv_chunk_size,
            ),
            full_paged_kv_block_valid_mask: option_tensor_map_from_var_map(
                &self.full_paged_kv_block_valid_mask,
            ),
            full_block_table_signature: self.full_block_table_signature.clone(),
            rope_positions: Some(tensor_map_from_var_map(&self.rope_positions)),
            num_cached_tokens: metadata.num_cached_tokens.clone(),
            query_lens: metadata.query_lens.clone(),
            cu_seqlens_q: metadata.cu_seqlens_q.clone(),
            cu_seqlens_kv: metadata.cu_seqlens_kv.clone(),
            block_tables_row0_cpu: metadata.block_tables_row0_cpu.clone(),
            full_block_tables_row0_cpu: metadata.full_block_tables_row0_cpu.clone(),
            decode_tokens_cpu: metadata.decode_tokens_cpu.clone(),
            qsa_decode_graph,
        })
    }
}

pub(crate) fn cuda_decode_graphs_enabled() -> bool {
    #[cfg(feature = "cuda")]
    if hanzo_ml::quantized::cuda::cuda_profile_enabled() {
        return false;
    }
    crate::perf_flags::cuda_graphs_enabled()
}

/// Gate for `Zen6` / Zen 7 CUDA decode graphs (both NVFP4 safetensors and GGUF).
/// Default-on after SM121a hardware qualification; set `ENGINE_ZEN6_CUDA_GRAPHS=0`
/// (or `HANZO_ZEN6_CUDA_GRAPHS=0` / `ENGINE_CUDA_GRAPHS=0`) to force eager decode.
pub(crate) fn zen6_cuda_decode_graphs_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        match crate::engine_env_var("ENGINE_ZEN6_CUDA_GRAPHS", "HANZO_ZEN6_CUDA_GRAPHS") {
            Ok(v) => !matches!(
                v.trim(),
                "0" | "false" | "FALSE" | "no" | "NO" | "off" | "OFF"
            ),
            Err(_) => true,
        }
    })
}

pub(crate) fn cuda_prefill_graphs_enabled() -> bool {
    crate::perf_flags::cuda_prefill_graphs_enabled()
}

fn disable_event_tracking_for_capture(stream: &Arc<CudaStream>) -> bool {
    let restore = stream.context().is_event_tracking();
    if restore {
        unsafe { stream.context().disable_event_tracking() };
    }
    restore
}

fn restore_event_tracking_after_capture(stream: &Arc<CudaStream>, restore: bool) {
    if restore {
        unsafe { stream.context().enable_event_tracking() };
    }
}

fn end_cuda_capture_discard(stream: &Arc<CudaStream>) {
    if matches!(
        stream.capture_status(),
        Ok(status) if status != sys::CUstreamCaptureStatus::CU_STREAM_CAPTURE_STATUS_NONE
    ) {
        let _ = CudaGraphHandle::end_capture(stream);
    }
}

/// Captures `forward` into a CUDA graph while copying its output into a pre-allocated persistent
/// buffer before `cuStreamEndCapture`, ensuring every capture-allocated tensor is freed inside
/// the graph rather than aliasing virtual addresses across nodes on replay.
pub(crate) fn capture_cuda_graph_with_output(
    device: &Device,
    output_template: &Tensor,
    forward: impl FnOnce() -> hanzo_ml::Result<Tensor>,
) -> hanzo_ml::Result<(CudaGraphHandle, Tensor)> {
    let Device::Cuda(cuda_device) = device else {
        hanzo_ml::bail!("CUDA graph expected a CUDA device");
    };
    let output_var = Var::from_tensor(output_template)?;
    let stream = cuda_device.cuda_stream();
    let restore_event_tracking = disable_event_tracking_for_capture(&stream);
    let _htod_cache_guard = cuda_device.enable_cuda_graph_htod_cache();

    if let Err(err) = stream.begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_RELAXED)
    {
        restore_event_tracking_after_capture(&stream, restore_event_tracking);
        return Err(
            hanzo_ml::Error::msg(err.to_string()).context("CUDA graph begin capture failed")
        );
    }

    match forward() {
        Ok(captured_output) => {
            if let Err(err) = output_var.set(&captured_output) {
                drop(captured_output);
                end_cuda_capture_discard(&stream);
                restore_event_tracking_after_capture(&stream, restore_event_tracking);
                return Err(err);
            }
            drop(captured_output);
        }
        Err(err) => {
            end_cuda_capture_discard(&stream);
            restore_event_tracking_after_capture(&stream, restore_event_tracking);
            return Err(err);
        }
    }

    let graph = match CudaGraphHandle::end_capture(&stream) {
        Ok(Some(graph)) => graph,
        Ok(None) => {
            restore_event_tracking_after_capture(&stream, restore_event_tracking);
            return Err(hanzo_ml::Error::msg("CUDA graph capture returned no graph"));
        }
        Err(err) => {
            restore_event_tracking_after_capture(&stream, restore_event_tracking);
            return Err(err);
        }
    };
    restore_event_tracking_after_capture(&stream, restore_event_tracking);

    graph.upload()?;

    Ok((graph, output_var.as_detached_tensor()))
}

fn device_location_sort_key(location: &DeviceLocation) -> (u8, usize) {
    match location {
        DeviceLocation::Cpu => (0, 0),
        DeviceLocation::Cuda { gpu_id } => (1, *gpu_id),
        DeviceLocation::Metal { gpu_id } => (2, *gpu_id),
    }
}

fn push_graph_tensor_keys(
    name: &'static str,
    map: Option<&HashMap<DeviceLocation, Tensor>>,
    keys: &mut Vec<CudaGraphTensorKey>,
) {
    if let Some(map) = map {
        keys.extend(map.iter().map(|(location, tensor)| CudaGraphTensorKey {
            name,
            location: *location,
            shape: tensor.dims().to_vec(),
            dtype: tensor.dtype(),
        }));
    }
}

fn bucket_context_len(
    map: Option<&HashMap<DeviceLocation, Tensor>>,
    block_size: usize,
) -> Option<usize> {
    map.and_then(|map| map.values().next())
        .and_then(|tensor| tensor.dims().last().copied())
        .map(|blocks| blocks * block_size)
}

fn bucket_context_len_from_vars(map: &Option<CudaGraphVarMap>, block_size: usize) -> Option<usize> {
    map.as_ref()
        .and_then(|map| map.values().next())
        .and_then(|tensor| tensor.dims().last().copied())
        .map(|blocks| blocks * block_size)
}

fn signature_changed(previous: &Option<Vec<u64>>, current: &Option<Vec<u64>>) -> bool {
    match (previous, current) {
        (Some(previous), Some(current)) => previous != current,
        _ => true,
    }
}

fn var_map_from_tensor_map(
    map: &HashMap<DeviceLocation, Tensor>,
) -> hanzo_ml::Result<CudaGraphVarMap> {
    map.iter()
        .map(|(location, tensor)| Ok((*location, Var::from_tensor(tensor)?)))
        .collect()
}

fn option_var_map_from_tensor_map(
    map: Option<&HashMap<DeviceLocation, Tensor>>,
) -> hanzo_ml::Result<Option<CudaGraphVarMap>> {
    map.map(var_map_from_tensor_map).transpose()
}

fn tensor_map_from_var_map(map: &CudaGraphVarMap) -> HashMap<DeviceLocation, Tensor> {
    map.iter()
        .map(|(location, var)| (*location, var.as_detached_tensor()))
        .collect()
}

fn option_tensor_map_from_var_map(
    map: &Option<CudaGraphVarMap>,
) -> Option<HashMap<DeviceLocation, Tensor>> {
    map.as_ref().map(tensor_map_from_var_map)
}

fn copy_var_map(
    dst: &CudaGraphVarMap,
    src: &HashMap<DeviceLocation, Tensor>,
    name: &str,
) -> hanzo_ml::Result<()> {
    if dst.len() != src.len() {
        hanzo_ml::bail!("{name} device count changed during CUDA graph replay");
    }
    for (location, dst) in dst {
        let src = src
            .get(location)
            .ok_or_else(|| hanzo_ml::Error::msg(format!("{name} missing {location:?}")))?;
        dst.set(src)?;
    }
    Ok(())
}

fn copy_option_var_map(
    dst: &Option<CudaGraphVarMap>,
    src: Option<&HashMap<DeviceLocation, Tensor>>,
    name: &str,
) -> hanzo_ml::Result<()> {
    match (dst, src) {
        (Some(dst), Some(src)) => copy_var_map(dst, src, name),
        (None, None) => Ok(()),
        _ => hanzo_ml::bail!("{name} changed optional state during CUDA graph replay"),
    }
}

fn rope_positions_tensor(seqlen_offsets: &[usize], device: &Device) -> hanzo_ml::Result<Tensor> {
    let mut positions = Vec::with_capacity(seqlen_offsets.len());
    for offset in seqlen_offsets {
        positions.push(u32::try_from(*offset).map_err(hanzo_ml::Error::wrap)?);
    }
    Tensor::from_vec(positions, (seqlen_offsets.len(),), device)
}

fn rope_positions_var_map(
    slot_mappings: &HashMap<DeviceLocation, Tensor>,
    seqlen_offsets: &[usize],
) -> hanzo_ml::Result<CudaGraphVarMap> {
    slot_mappings
        .iter()
        .map(|(location, tensor)| {
            let positions = rope_positions_tensor(seqlen_offsets, tensor.device())?;
            Ok((*location, Var::from_tensor(&positions)?))
        })
        .collect()
}

fn copy_rope_positions(dst: &CudaGraphVarMap, seqlen_offsets: &[usize]) -> hanzo_ml::Result<()> {
    for dst in dst.values() {
        let positions = rope_positions_tensor(seqlen_offsets, dst.device())?;
        dst.set(&positions)?;
    }
    Ok(())
}

fn qsa_table_blocks_from_metadata(metadata: &PagedAttentionInputMetadata) -> usize {
    metadata
        .full_block_tables
        .as_ref()
        .or(metadata.block_tables.as_ref())
        .or(metadata.full_paged_kv_indices.as_ref())
        .or(metadata.paged_kv_indices.as_ref())
        .and_then(|map| map.values().next())
        .and_then(|tensor| tensor.dims().last().copied())
        .unwrap_or(0)
}

fn qsa_step_words_tensor(
    cfg: qsa::Config,
    offset: usize,
    device: &Device,
) -> hanzo_ml::Result<Tensor> {
    let words = qsa::decode_graph_step_words(cfg, offset);
    let len = words.len();
    Tensor::from_vec(words, (len,), device)
}

fn qsa_step_words_var_map(
    slot_mappings: &HashMap<DeviceLocation, Tensor>,
    cfg: qsa::Config,
    offset: usize,
) -> hanzo_ml::Result<CudaGraphVarMap> {
    slot_mappings
        .iter()
        .map(|(location, tensor)| {
            let words = qsa_step_words_tensor(cfg, offset, tensor.device())?;
            Ok((*location, Var::from_tensor(&words)?))
        })
        .collect()
}

fn copy_qsa_step_words(
    dst: &CudaGraphVarMap,
    cfg: qsa::Config,
    offset: usize,
) -> hanzo_ml::Result<()> {
    for dst in dst.values() {
        let words = qsa_step_words_tensor(cfg, offset, dst.device())?;
        dst.set(&words)?;
    }
    Ok(())
}

fn qsa_ends_tensor_map(
    slot_mappings: &HashMap<DeviceLocation, Tensor>,
    cfg: qsa::Config,
    cap_groups: usize,
) -> hanzo_ml::Result<HashMap<DeviceLocation, Tensor>> {
    let ends = qsa::decode_graph_group_ends(cfg, cap_groups);
    let len = ends.len();
    slot_mappings
        .iter()
        .map(|(location, tensor)| {
            Ok((
                *location,
                Tensor::from_vec(ends.clone(), (len,), tensor.device())?,
            ))
        })
        .collect()
}

fn flashinfer_qsa_table_u32_tensor(
    metadata: &PagedAttentionInputMetadata,
    table_len: usize,
    device: &Device,
) -> hanzo_ml::Result<Tensor> {
    let mut vals = vec![0u32; table_len];
    if let Some(row0) = metadata
        .full_block_tables_row0_cpu
        .as_ref()
        .or(metadata.block_tables_row0_cpu.as_ref())
    {
        for (dst, &src) in vals.iter_mut().zip(row0.iter()) {
            *dst = src as u32;
        }
        return Tensor::from_vec(vals, (table_len,), device);
    }
    if let Some(indices) = metadata
        .full_paged_kv_indices
        .as_ref()
        .or(metadata.paged_kv_indices.as_ref())
        .and_then(|m| m.get(&device.location()).or_else(|| m.values().next()))
    {
        let cpu = indices.to_device(&Device::Cpu)?;
        match cpu.dtype() {
            DType::I32 => {
                for (dst, src) in vals.iter_mut().zip(cpu.to_vec1::<i32>()?) {
                    *dst = src as u32;
                }
            }
            DType::U32 => {
                for (dst, src) in vals.iter_mut().zip(cpu.to_vec1::<u32>()?) {
                    *dst = src;
                }
            }
            other => {
                hanzo_ml::bail!("QSA graph table: unexpected paged_kv_indices dtype {other:?}")
            }
        }
    }
    Tensor::from_vec(vals, (table_len,), device)
}

fn flashinfer_qsa_table_var_map(
    slot_mappings: &HashMap<DeviceLocation, Tensor>,
    metadata: &PagedAttentionInputMetadata,
    table_len: usize,
) -> hanzo_ml::Result<CudaGraphVarMap> {
    slot_mappings
        .iter()
        .map(|(location, tensor)| {
            let table = flashinfer_qsa_table_u32_tensor(metadata, table_len, tensor.device())?;
            Ok((*location, Var::from_tensor(&table)?))
        })
        .collect()
}

fn copy_flashinfer_qsa_table(
    dst: &CudaGraphVarMap,
    metadata: &PagedAttentionInputMetadata,
    table_len: usize,
) -> hanzo_ml::Result<()> {
    for dst in dst.values() {
        let table = flashinfer_qsa_table_u32_tensor(metadata, table_len, dst.device())?;
        dst.set(&table)?;
    }
    Ok(())
}

fn flatten_1d_tensor_map_from_var_map(
    map: &CudaGraphVarMap,
) -> hanzo_ml::Result<HashMap<DeviceLocation, Tensor>> {
    map.iter()
        .map(|(location, var)| {
            let t = var.as_detached_tensor();
            let len = t.elem_count();
            Ok((*location, t.reshape((len,))?))
        })
        .collect()
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::capture_cuda_graph_with_output;
    use hanzo_ml::{DType, Device, Tensor, Var};

    #[test]
    fn capture_with_output_replays_independently_into_distinct_buffers() -> hanzo_ml::Result<()> {
        let test_name = concat!(
            module_path!(),
            "::capture_with_output_replays_independently_into_distinct_buffers"
        );
        let exact = std::env::args().any(|arg| arg == test_name);
        if !exact
            && crate::engine_env_os(
                "ENGINE_CUDA_CAPTURE_ISOLATED",
                "HANZO_CUDA_CAPTURE_ISOLATED",
            )
            .is_none()
        {
            let exe = std::env::current_exe().map_err(hanzo_ml::Error::wrap)?;
            let out = std::process::Command::new(exe)
                .arg("--exact")
                .arg(test_name)
                .env("ENGINE_CUDA_CAPTURE_ISOLATED", "1")
                .output()
                .map_err(hanzo_ml::Error::wrap)?;
            if !out.status.success() {
                hanzo_ml::bail!(
                    "isolated CUDA graph replay test failed ({}):\n{}\n{}",
                    out.status,
                    String::from_utf8_lossy(&out.stdout),
                    String::from_utf8_lossy(&out.stderr)
                );
            }
            return Ok(());
        }

        let Ok(dev) = Device::new_cuda_with_stream(0) else {
            return Ok(());
        };
        if let Device::Cuda(cuda) = &dev {
            unsafe { cuda.disable_event_tracking() };
        }

        let in_a = Var::new(&[1.0f32, 2.0, 3.0, 4.0], &dev)?;
        let scale_a = Tensor::new(&[2.0f32, 2.0, 2.0, 2.0], &dev)?;
        let warmup_a = (in_a.as_detached_tensor() * &scale_a)?;
        dev.synchronize()?;
        let (graph_a, out_a) = capture_cuda_graph_with_output(&dev, &warmup_a, || {
            (in_a.as_detached_tensor() * &scale_a)? + 1.0
        })?;

        let in_b = Var::new(&[10.0f32, 20.0, 30.0, 40.0], &dev)?;
        let bias_b = Tensor::new(&[5.0f32, 6.0, 7.0, 8.0], &dev)?;
        let warmup_b = (in_b.as_detached_tensor() + &bias_b)?;
        dev.synchronize()?;
        let (graph_b, out_b) = capture_cuda_graph_with_output(&dev, &warmup_b, || {
            let t = (in_b.as_detached_tensor() + &bias_b)?;
            t.to_dtype(DType::F32)
        })?;

        for step in 1..=3 {
            let s = step as f32;
            in_a.set(&Tensor::new(&[s, s + 1.0, s + 2.0, s + 3.0], &dev)?)?;
            in_b.set(&Tensor::new(
                &[10.0 * s, 10.0 * s, 10.0 * s, 10.0 * s],
                &dev,
            )?)?;
            graph_a.launch()?;
            graph_b.launch()?;
            dev.synchronize()?;

            let got_a = out_a.to_vec1::<f32>()?;
            let got_b = out_b.to_vec1::<f32>()?;
            assert_eq!(
                got_a,
                vec![
                    2.0 * s + 1.0,
                    2.0 * (s + 1.0) + 1.0,
                    2.0 * (s + 2.0) + 1.0,
                    2.0 * (s + 3.0) + 1.0
                ]
            );
            assert_eq!(
                got_b,
                vec![
                    10.0 * s + 5.0,
                    10.0 * s + 6.0,
                    10.0 * s + 7.0,
                    10.0 * s + 8.0
                ]
            );
        }

        Ok(())
    }

    #[test]
    fn qsa_flashinfer_decode_graph_buffers_update_table_and_step_words() -> hanzo_ml::Result<()> {
        use super::{CudaDecodeGraphKey, CudaDecodeGraphMetadataBuffers};
        use crate::models::qsa;
        use crate::pipeline::text_models_inputs_processor::PagedAttentionInputMetadata;
        use std::collections::HashMap;
        use std::sync::Arc;

        let Ok(dev) = Device::new_cuda_with_stream(0) else {
            return Ok(());
        };
        let loc = dev.location();
        let cfg = qsa::Config::new(4, 64, 4, 2048)?;
        let block_size = 16usize;
        let ids = Tensor::from_vec(vec![7u32], (1, 1), &dev)?;

        let make_fi_meta = |pos: usize,
                            blocks: &[usize],
                            sig: u64|
         -> hanzo_ml::Result<PagedAttentionInputMetadata> {
            let mut m = PagedAttentionInputMetadata::dummy(&dev)?;
            m.block_size = Some(block_size);
            m.slot_mappings =
                HashMap::from([(loc, Tensor::from_vec(vec![pos as i64], (1, 1), &dev)?)]);
            m.block_tables = None;
            let mut indices = vec![0i32; 144];
            for (i, &b) in blocks.iter().enumerate() {
                indices[i] = b as i32;
            }
            m.paged_kv_indices = Some(HashMap::from([(
                loc,
                Tensor::from_vec(indices, 144, &dev)?,
            )]));
            m.block_tables_row0_cpu = Some(Arc::new(blocks.to_vec()));
            m.block_table_signature = Some(vec![sig]);
            Ok(m)
        };

        let blocks1: Vec<usize> = (0..129).collect();
        let m1 = make_fi_meta(2051, &blocks1, 129)?;
        let key1 = CudaDecodeGraphKey::new(&ids, &m1, block_size)?.with_qsa_mode(
            Some(cfg),
            &[2051],
            &m1,
            block_size,
        );
        let (mut bufs, rebound) =
            CudaDecodeGraphMetadataBuffers::new_with_qsa(&m1, &[2051], block_size, Some(cfg))?;
        let qsa_meta = rebound
            .qsa_decode_graph
            .as_ref()
            .expect("qsa graph metadata attached");
        assert!(qsa_meta.closes_group);
        assert_eq!(qsa_meta.sparse_out_width, Some(2048));
        let bt_view = qsa_meta.block_table.get(&loc).expect("u32 block table");
        assert_eq!(bt_view.dtype(), DType::U32);
        assert_eq!(bt_view.dims(), &[144]);
        let sw_view = qsa_meta.step_words.get(&loc).expect("step words");
        assert_eq!(
            sw_view.to_vec1::<u32>()?,
            vec![513, 2052, 0, 2048, 2049, 2050]
        );

        // Advance to next phase-0 step with a newly allocated block 129 -> same key, in-place copy!
        let blocks2: Vec<usize> = (0..130).collect();
        let m2 = make_fi_meta(2067, &blocks2, 130)?;
        let key2 = CudaDecodeGraphKey::new(&ids, &m2, block_size)?.with_qsa_mode(
            Some(cfg),
            &[2067],
            &m2,
            block_size,
        );
        assert_eq!(key1, key2);
        bufs.copy_from(&m2, &[2067])?;
        dev.synchronize()?;
        assert_eq!(
            sw_view.to_vec1::<u32>()?,
            vec![517, 2068, 0, 2064, 2065, 2066]
        );
        let bt_vals = bt_view.to_vec1::<u32>()?;
        assert_eq!(bt_vals[128], 128);
        assert_eq!(bt_vals[129], 129);
        assert_eq!(bt_vals[130], 0);
        Ok(())
    }
}
