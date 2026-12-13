//! Native NVFP4 checkpoint writer: ModelOpt's weight recipe, streaming and CPU-only.
//!
//! [`block`] is the per-tensor arithmetic, [`convert`] turns a BF16 shard into a quantized shard
//! one tensor at a time, and [`config`] declares the recipe in the checkpoint's JSON.

pub mod block;
pub mod config;
pub mod convert;
pub mod parity;
pub mod tap;

#[cfg(test)]
mod tests;
