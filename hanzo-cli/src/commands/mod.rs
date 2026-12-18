//! Command implementations for hanzo-cli

pub(crate) mod advertise;
mod bench;
mod board;
mod cache;
mod calibrate;
pub(crate) mod config;
mod distill;
mod doctor;
mod eval;
mod login;
pub(crate) mod quant;
mod quantize;
mod run;
pub(crate) mod serve;
mod train;
mod tune;
mod zen;

pub use bench::{run_bench, BenchArgs};
pub use board::run_board;
pub use cache::{run_cache_delete, run_cache_list};
pub use calibrate::{run_calibrate, CalibrateArgs};
pub use config::run_from_config;
pub use distill::{run_distill_cmd, DistillRunConfig};
pub use doctor::run_doctor;
pub use eval::run_eval;
pub use login::run_login;
pub use quantize::run_quantize;
pub use run::run_interactive;
pub use serve::run_server;
pub use train::{run_train, TrainRunConfig};
pub use tune::{run_tune, run_tune_sweep, TuneSweepArgs};
pub use zen::run_zen;
