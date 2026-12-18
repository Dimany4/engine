pub(crate) mod cuda_mempool;
pub(crate) mod debug;
pub(crate) mod fast_tokenizer;
pub(crate) mod gguf_metadata;
pub mod memory_admission;
pub(crate) mod memory_usage;
pub(crate) mod model_config;
pub(crate) mod normal;
pub(crate) mod progress;
pub(crate) mod tiktoken;
pub(crate) mod tokenizer;
pub(crate) mod tokens;
pub(crate) mod unvarbuilder;
pub(crate) mod varbuilder_utils;

#[doc(hidden)]
#[macro_export]
macro_rules! get_mut_arcmutex {
    ($thing:expr) => {
        loop {
            if let Ok(inner) = $thing.try_lock() {
                break inner;
            }
            // Yield to allow other threads to make progress and release the lock.
            // This prevents deadlock when a spawned async task busy-loops while
            // another task holds the lock across an await point.
            std::thread::yield_now();
        }
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! handle_seq_error {
    ($fallible:expr, $response:expr) => {
        match $fallible {
            Ok(v) => v,
            Err(e) => {
                use $crate::response::Response;
                if let Err(_) = $response.send(Response::InternalError(e.into())).await {
                    tracing::warn!("Receiver disconnected");
                }
                return;
            }
        }
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! handle_seq_error_ok {
    ($fallible:expr, $response:expr) => {
        match $fallible {
            Ok(v) => v,
            Err(e) => {
                use $crate::response::Response;
                if let Err(_) = $response.send(Response::InternalError(e.into())).await {
                    tracing::warn!("Receiver disconnected");
                }
                return Ok(());
            }
        }
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! handle_seq_error_stateaware_ok {
    ($fallible:expr, $seq:expr) => {
        match $fallible {
            Ok(v) => v,
            Err(e) => {
                use $crate::response::Response;
                use $crate::sequence::SequenceState;
                if let Err(_) = $seq
                    .responder()
                    .send(Response::InternalError(e.into()))
                    .await
                {
                    tracing::warn!("Receiver disconnected");
                }
                $seq.record_error_terminal_trace();
                $seq.set_state(SequenceState::Error);
                return Ok(());
            }
        }
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! handle_pipeline_forward_error {
    ($stage: tt, $fallible:expr, $seq_slice:expr, $pipeline:expr, $label:tt, $prefix_cacher:expr) => {
        match $fallible {
            Ok(v) => v,
            Err(e) => {
                // Auto-retry on iOS Metal background GPU error: when the iOS app
                // goes to background, Metal rejects command buffers. We detect this,
                // reset cache, sleep, and let the engine loop retry. Sequences stay
                // in the scheduler (still in Running state) and are re-scheduled.
                #[cfg(feature = "metal")]
                {
                    let err_str = e.to_string();
                    if err_str.contains("Insufficient Permission")
                        || err_str.contains("BackgroundExecutionNotPermitted")
                    {
                        tracing::warn!(
                            "Metal GPU background error detected (iOS app likely in background). \
                             Pausing 1s before retry..."
                        );
                        {
                            let p = get_mut_arcmutex!($pipeline);
                            p.set_none_cache($seq_slice, true, true, false);
                        }
                        get_mut_arcmutex!($prefix_cacher).evict_all_caches().unwrap();
                        tokio::time::sleep(std::time::Duration::from_secs(1)).await;
                        continue $label;
                    }
                }

                let (tokenizer, pipeline_name) = {
                    let pipeline = get_mut_arcmutex!($pipeline);
                    let pipeline_name = pipeline.name();
                    let tokenizer = pipeline.tokenizer();
                    (tokenizer, pipeline_name)
                };
                use $crate::response::Response;
                use $crate::sequence::SequenceState;
                use $crate::response::SYSTEM_FINGERPRINT;
                use tracing::error;
                error!("{} - Model failed with error: {:?}", $stage, &e);
                for seq in $seq_slice.iter_mut() {
                    // Step 1: Add all choices to groups
                    let start = seq.prompt_tokens().min(seq.get_toks().len());
                    let res = match &tokenizer {
                        Some(tok) => match tok.decode(&seq.get_toks()[start..], false) {
                            Ok(t) => t,
                            Err(_) => "".to_string(),
                        },
                        None => "".to_string(),
                    };

                    if seq.get_mut_group().is_chat {
                        let choice = Choice {
                            finish_reason: "error".to_string(),
                            index: seq.get_response_index(),
                            message: ResponseMessage {
                                content: Some(res),
                                role: "assistant".to_string(),
                                tool_calls: None,
                                reasoning_content: None,
                            },
                            logprobs: None,
                        };
                        seq.add_choice_to_group(choice);
                    } else {
                        let choice = CompletionChoice {
                            finish_reason: "error".to_string(),
                            index: seq.get_response_index(),
                            text: res,
                            logprobs: None,
                        };
                        seq.add_completion_choice_to_group(choice);
                    }
                }
                for seq in $seq_slice.iter_mut() {
                    // Step 2: Respond with all groups
                    let group = seq.get_mut_group();

                    if group.is_chat {
                        let partial_completion_response = ChatCompletionResponse {
                            id: seq.id().to_string(),
                            choices: group.get_choices().to_vec(),
                            created: seq.creation_time(),
                            model: pipeline_name.clone(),
                            system_fingerprint: SYSTEM_FINGERPRINT.to_string(),
                            object: "chat.completion".to_string(),
                            usage: group.get_usage(),
                            agentic_tool_calls: None,
                            files: None,
                            session_id: None,
                        };

                        if let Err(send_err) = seq.responder()
                            .send(Response::ModelError(
                                e.to_string(),
                                partial_completion_response,
                            ))
                            .await
                        {
                            tracing::warn!(
                                "Failed to send chat model error to client for seq {}: {} (client likely disconnected)",
                                seq.id(),
                                send_err
                            );
                        }
                    } else {
                        let partial_completion_response = CompletionResponse {
                            id: seq.id().to_string(),
                            choices: group.get_completion_choices(),
                            created: seq.creation_time(),
                            model: pipeline_name.clone(),
                            system_fingerprint: SYSTEM_FINGERPRINT.to_string(),
                            object: "text_completion".to_string(),
                            usage: group.get_usage(),
                        };

                        if let Err(send_err) = seq.responder()
                            .send(Response::CompletionModelError(
                                e.to_string(),
                                partial_completion_response,
                            ))
                            .await
                        {
                            tracing::warn!(
                                "Failed to send completion model error to client for seq {}: {} (client likely disconnected)",
                                seq.id(),
                                send_err
                            );
                        }
                    }
                }
                for seq in $seq_slice.iter_mut() {
                    // Step 3: Set state - This cannot be done in Step 2 as `group` is locking the refcell
                    seq.record_error_terminal_trace();
                    seq.set_state(SequenceState::Error);
                }

                let p = get_mut_arcmutex!($pipeline);
                // Also reset non granular state because:
                // - The sequence is gone
                // - We should reset the state then, including draft.
                p.set_none_cache($seq_slice, true, true, false);
                get_mut_arcmutex!($prefix_cacher).evict_all_caches().unwrap();

                continue $label;
            }
        }
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! get_mut_group {
    ($this:expr) => {
        loop {
            if let Ok(inner) = $this.group.try_lock() {
                break inner;
            }
            // Yield to allow other threads to make progress and release the lock.
            std::thread::yield_now();
        }
    };
}

#[doc(hidden)]
#[macro_export]
macro_rules! serde_default_fn {
    ($t:ty, $name:ident, $v:expr) => {
        fn $name() -> $t {
            $v
        }
    };
}

/// `true` if built with CUDA (requires Unix) / Metal / ROCm / Vulkan
#[cfg(any(
    all(feature = "cuda", target_family = "unix"),
    feature = "metal",
    feature = "rocm",
    feature = "vulkan"
))]
pub const fn paged_attn_supported() -> bool {
    true
}

/// `true` if NOT built with CUDA (requires Unix) / Metal / ROCm / Vulkan
#[cfg(not(any(
    all(feature = "cuda", target_family = "unix"),
    feature = "metal",
    feature = "rocm",
    feature = "vulkan"
)))]
pub const fn paged_attn_supported() -> bool {
    false
}

/// Whether PagedAttention is on for `device` when nobody asks either way. The server, the CLI and
/// the bench all take this answer, so a benchmark measures what is served.
///
/// On CUDA and ROCm a paged KV cache is position-invariant, which is what lets a decode step
/// replay as a captured graph. Metal keeps its contiguous cache. On Vulkan, discrete high-VRAM
/// cards (e.g. Intel Arc B580 12GB, Arc Pro B50 16GB, Arc Pro B60 24GB) default PagedAttention ON
/// to avoid contiguous KV fragmentation across concurrent sequences; unified-memory APUs / iGPUs
/// (Core Ultra Xe2/Xe3, AMD Radeon 8060S) stay opt-in until the partitioned paged kernel is wired
/// unless DFlash 2 enables it.
pub fn paged_attn_default(device: &hanzo_ml::Device) -> bool {
    if !paged_attn_supported() {
        return false;
    }
    if device.is_cuda() || device.is_rocm() || crate::distributed::use_nccl() {
        return true;
    }
    #[cfg(feature = "vulkan")]
    if device.is_vulkan() {
        return crate::vulkan::device_info::vulkan_device_info(device)
            .is_some_and(|info| info.paged_attn_default());
    }
    false
}

/// `true` if built with the `flash-attn` or `flash-attn-v3` features, false otherwise.
#[cfg(not(any(feature = "flash-attn", feature = "flash-attn-v3")))]
pub const fn using_flash_attn() -> bool {
    false
}

/// `true` if built with `flash-attn`/`flash-attn-v3` AND flash is runtime-enabled.
///
/// Default ON for dense safetensors prefill: verified byte-exact vs eager and ~1.3-2.5x faster on
/// CUDA (flat vs prompt length). hanzo-flash-attn >= 0.11.35 keeps the bf16 softmax
/// probabilities in the f16 kernel's 10 mantissa bits (flash-attn-2 otherwise rounds P to bf16's 7
/// before P*V, which can tip repetition-prone bf16 generation into degenerate loops). GGUF/quantized
/// models stay eager -- they forward_attn without FlashParams and flash corrupts their prefill --
/// gated at CausalMaskConfig::gguf, not here. Flash flips behavior at MANY sites (mask construction,
/// paged attention, input processors, run_attention), so one predicate gates them consistently;
/// `ENGINE_FLASH_PREFILL=0` (or `FLASH_PREFILL=0`) forces eager everywhere. Read once, cached.
#[cfg(any(feature = "flash-attn", feature = "flash-attn-v3"))]
pub fn using_flash_attn() -> bool {
    use std::sync::OnceLock;
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        engine_env_var("ENGINE_FLASH_PREFILL", "FLASH_PREFILL")
            .or_else(|_| std::env::var("HANZO_FLASH_PREFILL"))
            .map(|v| !matches!(v.as_str(), "0" | "false" | "FALSE" | "no" | "off"))
            .unwrap_or(true)
    })
}

// Read canonical `ENGINE_*` env var first; fall back to `legacy_name` only when `ENGINE_*` is unset.
pub fn engine_env_var(engine_name: &str, legacy_name: &str) -> Result<String, std::env::VarError> {
    match std::env::var(engine_name) {
        Err(std::env::VarError::NotPresent) => std::env::var(legacy_name),
        res => res,
    }
}

// Read canonical `ENGINE_*` OsString env var first; fall back to `legacy_name` only when `ENGINE_*` is unset.
pub fn engine_env_os(engine_name: &str, legacy_name: &str) -> Option<std::ffi::OsString> {
    std::env::var_os(engine_name).or_else(|| std::env::var_os(legacy_name))
}

// Parse a boolean env var checking `ENGINE_*` first and falling back to `legacy_name` when `ENGINE_*` is unset.
pub fn engine_env_bool(engine_name: &str, legacy_name: &str, default: bool) -> bool {
    let raw = match std::env::var(engine_name) {
        Ok(v) => Some(v),
        Err(std::env::VarError::NotPresent) => std::env::var(legacy_name).ok(),
        Err(_) => return default,
    };
    match raw.as_deref().map(str::trim) {
        Some("1" | "true" | "TRUE" | "yes" | "YES" | "on" | "ON") => true,
        Some("0" | "false" | "FALSE" | "no" | "NO" | "off" | "OFF" | "legacy" | "LEGACY") => false,
        _ => default,
    }
}

#[cfg(test)]
mod env_tests {
    use super::{engine_env_bool, engine_env_os, engine_env_var};
    use std::sync::Mutex;

    static LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn engine_prefix_takes_precedence_over_legacy_hanzo() {
        let _g = LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let eng = "ENGINE_TEST_ENV_PRECEDENCE";
        let leg = "HANZO_TEST_ENV_PRECEDENCE";
        std::env::remove_var(eng);
        std::env::remove_var(leg);

        assert_eq!(
            engine_env_var(eng, leg),
            Err(std::env::VarError::NotPresent)
        );
        assert_eq!(engine_env_os(eng, leg), None);
        assert!(engine_env_bool(eng, leg, true));
        assert!(!engine_env_bool(eng, leg, false));

        std::env::set_var(leg, "0");
        assert_eq!(engine_env_var(eng, leg).as_deref(), Ok("0"));
        assert!(!engine_env_bool(eng, leg, true));

        std::env::set_var(eng, "1");
        assert_eq!(engine_env_var(eng, leg).as_deref(), Ok("1"));
        assert!(engine_env_bool(eng, leg, false));

        std::env::set_var(eng, "off");
        std::env::set_var(leg, "1");
        assert!(!engine_env_bool(eng, leg, true));

        std::env::remove_var(eng);
        std::env::remove_var(leg);
    }
}
