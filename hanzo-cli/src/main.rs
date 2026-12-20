//! `hanzo-engine` standalone binary — thin wrapper over [`hanzo_cli::run_main`].

use anyhow::Result;

#[cfg(any(test, all(target_arch = "aarch64", target_os = "macos")))]
mod arm_guard;

fn main() -> Result<()> {
    #[cfg(all(target_arch = "aarch64", target_os = "macos"))]
    arm_guard::check()?;

    // Default CUDA_DEVICE_ORDER=PCI_BUS_ID while single-threaded and before any CUDA
    // runtime initialization so `CUDA_VISIBLE_DEVICES=N` always matches `nvidia-smi` index N.
    hanzo_cli::ensure_cuda_device_order();

    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?
        .block_on(hanzo_cli::run_main())
}
