//! Execution device and dtype selection for `hanzo-train`.
//!
//! Resolves explicit user choices (`cpu`, `cuda[:N]`, `metal[:N]`, `rocm[:N]`,
//! `f32`, `bf16`, `f16`) as well as `auto` selection (preferring CUDA -> Metal
//! -> ROCm -> CPU, and BF16 on GPUs that support it vs F32 on CPU).

use std::fmt;
use std::str::FromStr;

use hanzo_ml::{DType, Device, DeviceLocation};
use serde::{Deserialize, Serialize};

/// Requested execution device for training.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrainDevice {
    /// Prefer CUDA(0) -> Metal(0) -> ROCm(0) -> Cpu depending on compiled features and runtime availability.
    #[default]
    Auto,
    /// Force CPU execution.
    Cpu,
    /// Explicit CUDA ordinal (`cuda` or `cuda:N`).
    Cuda(usize),
    /// Explicit Metal ordinal (`metal` or `metal:N`).
    Metal(usize),
    /// Explicit ROCm ordinal (`rocm` or `rocm:N`).
    Rocm(usize),
}

impl TrainDevice {
    /// Parse `"auto"`, `"cpu"`, `"cuda[:N]"`, `"metal[:N]"`, or `"rocm[:N]"`.
    pub fn parse(s: &str) -> anyhow::Result<Self> {
        let normalized = s.trim().to_ascii_lowercase();
        if normalized == "auto" {
            return Ok(Self::Auto);
        }
        if normalized == "cpu" {
            return Ok(Self::Cpu);
        }
        if let Some(ordinal) = parse_backend_ordinal(&normalized, "cuda")? {
            return Ok(Self::Cuda(ordinal));
        }
        if let Some(ordinal) = parse_backend_ordinal(&normalized, "metal")? {
            return Ok(Self::Metal(ordinal));
        }
        if let Some(ordinal) = parse_backend_ordinal(&normalized, "rocm")? {
            return Ok(Self::Rocm(ordinal));
        }
        anyhow::bail!(
            "invalid training device `{s}` (expected one of: auto, cpu, cuda[:N], metal[:N], rocm[:N])"
        )
    }
}

fn parse_backend_ordinal(input: &str, prefix: &str) -> anyhow::Result<Option<usize>> {
    if input == prefix {
        return Ok(Some(0));
    }
    if let Some(rest) = input.strip_prefix(prefix).and_then(|r| r.strip_prefix(':')) {
        if rest.is_empty() {
            anyhow::bail!("missing device ordinal in `{input}` (expected `{prefix}:<index>`)");
        }
        let idx = rest.parse::<usize>().map_err(|_| {
            anyhow::anyhow!(
                "invalid device ordinal `{rest}` in `{input}` (expected non-negative integer)"
            )
        })?;
        return Ok(Some(idx));
    }
    Ok(None)
}

impl FromStr for TrainDevice {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl fmt::Display for TrainDevice {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => write!(f, "auto"),
            Self::Cpu => write!(f, "cpu"),
            Self::Cuda(idx) => write!(f, "cuda:{idx}"),
            Self::Metal(idx) => write!(f, "metal:{idx}"),
            Self::Rocm(idx) => write!(f, "rocm:{idx}"),
        }
    }
}

/// Requested working dtype for frozen base weights and forward activations.
///
/// Trainable LoRA factors (`A`/`B`), AdamW moments, and loss reductions always stay
/// in `F32` for numerical stability and fused GPU optimizer kernel support.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TrainDType {
    /// `BF16` on GPUs that support it (CUDA/Metal/ROCm), `F32` on CPU.
    #[default]
    Auto,
    F32,
    BF16,
    F16,
}

impl TrainDType {
    /// Parse `"auto"`, `"f32"`/`"fp32"`, `"bf16"`/`"bfloat16"`, or `"f16"`/`"fp16"`.
    pub fn parse(s: &str) -> anyhow::Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "auto" => Ok(Self::Auto),
            "f32" | "fp32" | "float32" => Ok(Self::F32),
            "bf16" | "bfloat16" => Ok(Self::BF16),
            "f16" | "fp16" | "float16" => Ok(Self::F16),
            _ => anyhow::bail!(
                "invalid training dtype `{s}` (expected one of: auto, f32, bf16, f16)"
            ),
        }
    }
}

impl FromStr for TrainDType {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::parse(s)
    }
}

impl fmt::Display for TrainDType {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Auto => write!(f, "auto"),
            Self::F32 => write!(f, "f32"),
            Self::BF16 => write!(f, "bf16"),
            Self::F16 => write!(f, "f16"),
        }
    }
}

/// Resolve a [`TrainDevice`] to a live `hanzo_ml::Device`.
///
/// `TrainDevice::Auto` prefers CUDA(0) -> Metal(0) -> ROCm(0) -> CPU.
/// Explicit GPU devices fail with an actionable error if the feature was not
/// compiled in or the hardware ordinal is unavailable.
pub fn select_training_device(requested: TrainDevice) -> anyhow::Result<Device> {
    match requested {
        TrainDevice::Cpu => Ok(Device::Cpu),
        TrainDevice::Cuda(idx) => try_new_cuda(idx),
        TrainDevice::Metal(idx) => try_new_metal(idx),
        TrainDevice::Rocm(idx) => try_new_rocm(idx),
        TrainDevice::Auto => {
            #[cfg(feature = "cuda")]
            match Device::new_cuda(0) {
                Ok(dev) => return Ok(dev),
                Err(e) => {
                    tracing::debug!(error = %e, "CUDA unavailable during auto device selection")
                }
            }
            #[cfg(feature = "metal")]
            match Device::new_metal(0) {
                Ok(dev) => return Ok(dev),
                Err(e) => {
                    tracing::debug!(error = %e, "Metal unavailable during auto device selection")
                }
            }
            #[cfg(feature = "rocm")]
            match Device::new_rocm(0) {
                Ok(dev) => return Ok(dev),
                Err(e) => {
                    tracing::debug!(error = %e, "ROCm unavailable during auto device selection")
                }
            }
            Ok(Device::Cpu)
        }
    }
}

fn try_new_cuda(idx: usize) -> anyhow::Result<Device> {
    #[cfg(feature = "cuda")]
    {
        Device::new_cuda(idx)
            .map_err(|e| anyhow::anyhow!("failed to initialize CUDA device cuda:{idx}: {e}"))
    }
    #[cfg(not(feature = "cuda"))]
    {
        anyhow::bail!(
            "CUDA device cuda:{idx} requested, but hanzo-train was built without the `cuda` feature"
        )
    }
}

fn try_new_metal(idx: usize) -> anyhow::Result<Device> {
    #[cfg(feature = "metal")]
    {
        Device::new_metal(idx)
            .map_err(|e| anyhow::anyhow!("failed to initialize Metal device metal:{idx}: {e}"))
    }
    #[cfg(not(feature = "metal"))]
    {
        anyhow::bail!(
            "Metal device metal:{idx} requested, but hanzo-train was built without the `metal` feature"
        )
    }
}

fn try_new_rocm(idx: usize) -> anyhow::Result<Device> {
    #[cfg(feature = "rocm")]
    {
        Device::new_rocm(idx)
            .map_err(|e| anyhow::anyhow!("failed to initialize ROCm device rocm:{idx}: {e}"))
    }
    #[cfg(not(feature = "rocm"))]
    {
        anyhow::bail!(
            "ROCm device rocm:{idx} requested, but hanzo-train was built without the `rocm` feature"
        )
    }
}

/// Resolve a [`TrainDType`] for a concrete `device`.
///
/// `Auto` picks `BF16` on GPUs that support it (saving 2x base VRAM while LoRA
/// weights/moments remain in `F32`) and `F32` on CPU.
pub fn resolve_training_dtype(requested: TrainDType, device: &Device) -> DType {
    match requested {
        TrainDType::Auto => {
            if device.supports_bf16() {
                DType::BF16
            } else {
                DType::F32
            }
        }
        TrainDType::F32 => DType::F32,
        TrainDType::BF16 => DType::BF16,
        TrainDType::F16 => DType::F16,
    }
}

/// Resolve both execution device and working dtype together.
pub fn select_training_device_and_dtype(
    device: TrainDevice,
    dtype: TrainDType,
) -> anyhow::Result<(Device, DType)> {
    let resolved_device = select_training_device(device)?;
    let resolved_dtype = resolve_training_dtype(dtype, &resolved_device);
    Ok((resolved_device, resolved_dtype))
}

/// Canonical human/telemetry string for a resolved `hanzo_ml::Device`.
pub fn format_device(device: &Device) -> String {
    match device.location() {
        DeviceLocation::Cpu => "cpu".to_string(),
        DeviceLocation::Cuda { gpu_id } => format!("cuda:{gpu_id}"),
        DeviceLocation::Metal { gpu_id } => format!("metal:{gpu_id}"),
        #[cfg(feature = "rocm")]
        DeviceLocation::Rocm { gpu_id } => format!("rocm:{gpu_id}"),
        #[allow(unreachable_patterns)]
        other => format!("{other:?}").to_ascii_lowercase(),
    }
}

/// Canonical lowercase telemetry string for a `DType`.
pub fn format_dtype(dtype: DType) -> &'static str {
    match dtype {
        DType::F32 => "f32",
        DType::BF16 => "bf16",
        DType::F16 => "f16",
        DType::F64 => "f64",
        DType::U8 => "u8",
        DType::U32 => "u32",
        DType::I16 => "i16",
        DType::I32 => "i32",
        DType::I64 => "i64",
        _ => "other",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_train_device_valid_and_invalid() {
        assert_eq!(TrainDevice::parse("auto").unwrap(), TrainDevice::Auto);
        assert_eq!(TrainDevice::parse(" AUTO ").unwrap(), TrainDevice::Auto);
        assert_eq!(TrainDevice::parse("cpu").unwrap(), TrainDevice::Cpu);
        assert_eq!(TrainDevice::parse("cuda").unwrap(), TrainDevice::Cuda(0));
        assert_eq!(TrainDevice::parse("cuda:0").unwrap(), TrainDevice::Cuda(0));
        assert_eq!(TrainDevice::parse("cuda:3").unwrap(), TrainDevice::Cuda(3));
        assert_eq!(TrainDevice::parse("metal").unwrap(), TrainDevice::Metal(0));
        assert_eq!(
            TrainDevice::parse("metal:1").unwrap(),
            TrainDevice::Metal(1)
        );
        assert_eq!(TrainDevice::parse("rocm").unwrap(), TrainDevice::Rocm(0));
        assert_eq!(TrainDevice::parse("rocm:2").unwrap(), TrainDevice::Rocm(2));

        for bad in [
            "", "gpu", "tpu:0", "cuda:", "cuda:-1", "cuda:abc", "metal:", "rocm:foo", "cpu:0",
        ] {
            assert!(
                TrainDevice::parse(bad).is_err(),
                "expected `{bad}` to be rejected"
            );
        }
    }

    #[test]
    fn parse_train_dtype_valid_and_invalid() {
        assert_eq!(TrainDType::parse("auto").unwrap(), TrainDType::Auto);
        assert_eq!(TrainDType::parse("f32").unwrap(), TrainDType::F32);
        assert_eq!(TrainDType::parse("FP32").unwrap(), TrainDType::F32);
        assert_eq!(TrainDType::parse("bf16").unwrap(), TrainDType::BF16);
        assert_eq!(TrainDType::parse("bfloat16").unwrap(), TrainDType::BF16);
        assert_eq!(TrainDType::parse("f16").unwrap(), TrainDType::F16);
        assert_eq!(TrainDType::parse("fp16").unwrap(), TrainDType::F16);
        assert!(TrainDType::parse("int8").is_err());
        assert!(TrainDType::parse("").is_err());
    }

    #[test]
    fn select_training_device_cpu_and_auto() {
        let cpu = select_training_device(TrainDevice::Cpu).unwrap();
        assert!(cpu.is_cpu());
        assert_eq!(format_device(&cpu), "cpu");
        assert_eq!(resolve_training_dtype(TrainDType::Auto, &cpu), DType::F32);
        assert_eq!(resolve_training_dtype(TrainDType::BF16, &cpu), DType::BF16);
        assert_eq!(resolve_training_dtype(TrainDType::F16, &cpu), DType::F16);

        let (auto_dev, auto_dtype) =
            select_training_device_and_dtype(TrainDevice::Auto, TrainDType::Auto).unwrap();
        if auto_dev.is_cpu() {
            assert_eq!(auto_dtype, DType::F32);
        } else {
            assert_eq!(auto_dtype, DType::BF16);
        }
    }

    #[test]
    #[cfg(not(feature = "cuda"))]
    fn explicit_cuda_rejected_without_feature() {
        let err = select_training_device(TrainDevice::Cuda(0)).unwrap_err();
        assert!(err.to_string().contains("cuda"), "{err}");
    }

    #[test]
    #[cfg(not(feature = "metal"))]
    fn explicit_metal_rejected_without_feature() {
        let err = select_training_device(TrainDevice::Metal(0)).unwrap_err();
        assert!(err.to_string().contains("metal"), "{err}");
    }

    #[test]
    #[cfg(not(feature = "rocm"))]
    fn explicit_rocm_rejected_without_feature() {
        let err = select_training_device(TrainDevice::Rocm(0)).unwrap_err();
        assert!(err.to_string().contains("rocm"), "{err}");
    }
}
