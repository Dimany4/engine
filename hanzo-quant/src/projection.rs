//! Load-time hook over the projections a model builds, for training.
//!
//! Inside [`scope`], every projection `linear_no_bias` builds passes through the hook with its
//! checkpoint prefix, so a trainer can wrap it (frozen base with an input gradient, plus LoRA).
//! Models read [`training`] while loading to build the stateless, differentiable variants.

use std::cell::RefCell;
use std::rc::Rc;
use std::sync::Arc;

use crate::QuantMethod;

/// `(checkpoint prefix, in_dim, out_dim, layer)`; a bank's dims are per expert.
pub type Hook = Rc<dyn Fn(&str, usize, usize, Arc<dyn QuantMethod>) -> Arc<dyn QuantMethod>>;

thread_local! {
    static HOOK: RefCell<Option<Hook>> = const { RefCell::new(None) };
}

/// Runs `load` with `hook` installed on this thread.
pub fn scope<R>(hook: Hook, load: impl FnOnce() -> R) -> R {
    let prev = HOOK.with(|h| h.borrow_mut().replace(hook));
    let out = load();
    HOOK.with(|h| *h.borrow_mut() = prev);
    out
}

/// True while a [`scope`] is open on this thread.
pub fn training() -> bool {
    HOOK.with(|h| h.borrow().is_some())
}

/// Passes `layer` through the hook, if one is installed.
pub fn wrap(
    prefix: &str,
    in_dim: usize,
    out_dim: usize,
    layer: Arc<dyn QuantMethod>,
) -> Arc<dyn QuantMethod> {
    let hook = HOOK.with(|h| h.borrow().clone());
    match hook {
        Some(hook) => hook(prefix, in_dim, out_dim, layer),
        None => layer,
    }
}
