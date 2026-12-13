//! Activation ranges of the routed experts, collected while a model runs a calibration corpus.
//!
//! Each MoE layer reports two largest magnitudes per forward: its expert input (the one tensor
//! every expert's gate and up read) and its SwiGLU output (what every down reads). The tap keeps
//! the maxima over every forward and turns them into the layer's `input_scale`s.

use std::sync::Mutex;

use super::block::global_scale;
use super::convert::InputScales;

static TAP: Mutex<Option<Vec<(f32, f32)>>> = Mutex::new(None);

/// Start collecting for a model of `layers` layers, dropping what an earlier run collected.
pub fn start(layers: usize) {
    *TAP.lock().unwrap() = Some(vec![(0.0, 0.0); layers]);
}

/// Whether a collection is running; layers skip computing their ranges otherwise.
pub fn active() -> bool {
    TAP.lock().unwrap().is_some()
}

/// Fold one forward of layer `layer` into the maxima.
pub fn record(layer: usize, gate_up: f32, down: f32) {
    if let Some(v) = TAP.lock().unwrap().as_mut() {
        if let Some(e) = v.get_mut(layer) {
            *e = (e.0.max(gate_up), e.1.max(down));
        }
    }
}

/// Stop collecting and return the activation scales of what was seen.
pub fn finish() -> InputScales {
    let v = TAP.lock().unwrap().take().unwrap_or_default();
    InputScales {
        gate_up: v.iter().map(|x| global_scale(x.0)).collect(),
        down: v.iter().map(|x| global_scale(x.1)).collect(),
    }
}
