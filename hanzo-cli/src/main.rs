//! `hanzo-engine` standalone binary — thin wrapper over [`hanzo_cli::run_main`].

use anyhow::Result;

fn main() -> Result<()> {
    // Default CUDA_DEVICE_ORDER=PCI_BUS_ID while single-threaded and before any CUDA
    // runtime initialization so `CUDA_VISIBLE_DEVICES=N` always matches `nvidia-smi` index N.
    hanzo_cli::ensure_cuda_device_order();

    tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()?
        .block_on(hanzo_cli::run_main())
}
