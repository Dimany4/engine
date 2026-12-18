//! Optional per-request measurement at the sampler, before UTF-8 buffering and
//! response queueing. Only the holder of a request's response sender can observe
//! it. The registry never keeps that sender alive or retains data after Drop.
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;
use tokio::sync::mpsc::{Sender, WeakSender};

use crate::Response;

static ACTIVE: AtomicBool = AtomicBool::new(false);
static TRACES: Mutex<Vec<Trace>> = Mutex::new(Vec::new());

struct Trace {
    id: Arc<()>,
    channel: WeakSender<Response>,
    samples: Vec<Sample>,
    first: Option<tokio::sync::oneshot::Sender<()>>,
}

impl Trace {
    fn matches(&self, sender: &Sender<Response>) -> bool {
        self.channel
            .upgrade()
            .is_some_and(|tx| tx.same_channel(sender))
    }
}

/// One committed token, measured before the detokenizer may coalesce partial bytes.
#[derive(Debug)]
pub struct Sample {
    pub token: u32,
    pub at: Instant,
    pub step_start: Option<Instant>,
}

/// Attach before sending one single-choice request on a dedicated response channel.
pub struct TokenTrace(Arc<()>);

impl TokenTrace {
    pub fn start(sender: &Sender<Response>, expected: usize) -> anyhow::Result<Self> {
        Self::start_with_signal(sender, expected, None)
    }
    /// Notify a benchmark round to start background work alongside decode.
    pub fn start_with_signal(
        sender: &Sender<Response>,
        expected: usize,
        first: Option<tokio::sync::oneshot::Sender<()>>,
    ) -> anyhow::Result<Self> {
        let id = Arc::new(());
        let mut traces = TRACES.lock().unwrap_or_else(|e| e.into_inner());
        anyhow::ensure!(
            traces.iter().all(|t| !t.matches(sender)),
            "response channel is already being measured"
        );
        traces.push(Trace {
            first,
            channel: sender.downgrade(),
            id: Arc::clone(&id),
            samples: Vec::with_capacity(expected.min(16_384)),
        });
        ACTIVE.store(true, Ordering::Release);
        Ok(Self(id))
    }

    /// Take all samples on completion, then unregister the channel.
    pub fn finish(self) -> Vec<Sample> {
        let mut traces = TRACES.lock().unwrap_or_else(|e| e.into_inner());
        let samples = traces
            .iter_mut()
            .find(|t| Arc::ptr_eq(&t.id, &self.0))
            .map(|t| std::mem::take(&mut t.samples))
            .unwrap_or_default();
        drop(traces);
        samples
    }
}

impl Drop for TokenTrace {
    fn drop(&mut self) {
        let mut traces = TRACES.lock().unwrap_or_else(|e| e.into_inner());
        traces.retain(|t| !Arc::ptr_eq(&t.id, &self.0));
        ACTIVE.store(!traces.is_empty(), Ordering::Release);
    }
}

#[inline]
pub(crate) fn record(seq: &crate::sequence::Sequence, token: u32) {
    if ACTIVE.load(Ordering::Acquire) {
        push(
            Instant::now(),
            token,
            seq.step_start_instant,
            &seq.responder(),
        );
    }
}

fn push(at: Instant, token: u32, step_start: Option<Instant>, sender: &Sender<Response>) {
    let mut traces = TRACES.lock().unwrap_or_else(|e| e.into_inner());
    if let Some(trace) = traces.iter_mut().find(|t| t.matches(sender)) {
        if let Some(signal) = trace.first.take() {
            let _ = signal.send(());
        }
        trace.samples.push(Sample {
            token,
            at,
            step_start,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distinct_channels_isolate_samples_and_dropping_a_trace_cancels_it() {
        let (a, mut rx) = tokio::sync::mpsc::channel(1);
        let (b, _) = tokio::sync::mpsc::channel(1);
        let one = TokenTrace::start(&a, 2).unwrap();
        assert!(TokenTrace::start(&a, 2).is_err());
        let two = TokenTrace::start(&b, 2).unwrap();
        push(Instant::now(), 7, None, &a);
        push(Instant::now(), 77, None, &b);
        drop(two);
        let replacement = TokenTrace::start(&b, 2).unwrap();
        push(Instant::now(), 8, None, &a);
        drop(a);
        assert!(rx.is_closed());
        assert!(rx.try_recv().is_err());
        assert_eq!(
            one.finish().iter().map(|s| s.token).collect::<Vec<_>>(),
            [7, 8]
        );
        assert!(replacement.finish().is_empty());
    }
}
