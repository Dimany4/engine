//! Canonical single-flight `Weak<T>` resident registry primitive.
//!
//! Shared by both `hanzo-quant` (NVFP4 fused & stacked expert banks) and `hanzo-engine`
//! (FP8/AFQ PLE host-mmap tables and GGUF shared tensors) so every large resident weight
//! buffer across the stack obeys the exact same invariants:
//!
//! 1. **Weak ownership (`Weak<V>`):** the registry never pins memory alive; dropping the last
//!    model `Arc<V>` releases VRAM / host mmap immediately, and dead weak entries are pruned
//!    automatically.
//! 2. **True single-flight loading (zero TOCTOU race):** concurrent callers requesting the same
//!    key synchronize on a per-key `Condvar` slot so the loader executes **exactly once** while
//!    all peer callers wait and receive the identical `Arc<V>`.
//! 3. **Non-blocking across distinct keys & panic-safe:** the map lock is never held while
//!    executing `loader`, and an RAII drop guard removes the in-flight slot and wakes all
//!    waiters on error or panic so no waiter can ever deadlock.

use std::collections::HashMap;
use std::hash::Hash;
use std::sync::{Arc, Condvar, Mutex, Weak};

use hanzo_ml::{Error, Result};

/// Snapshot of runtime counters for a [`ResidentRegistry`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RegistryStats {
    /// Immediate cache hits where an existing `Weak<V>` upgraded cleanly.
    pub hits: u64,
    /// Cache misses where a caller became the single-flight loader.
    pub misses: u64,
    /// Concurrent callers that waited on an in-flight loader and shared its result.
    pub inflight_waits: u64,
    /// Number of currently live resident entries (`Weak::strong_count() > 0`).
    pub live_entries: usize,
    /// Total expired `Weak<V>` entries pruned over the lifetime of this registry.
    pub pruned: u64,
}

enum InflightState<V> {
    Pending,
    Ready(Arc<V>),
    Failed(String),
}

struct Inflight<V> {
    state: Mutex<InflightState<V>>,
    cvar: Condvar,
}

impl<V> Inflight<V> {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(InflightState::Pending),
            cvar: Condvar::new(),
        })
    }

    fn wait(&self) -> Result<Arc<V>> {
        let mut guard = self
            .state
            .lock()
            .expect("resident registry inflight poisoned");
        loop {
            match &*guard {
                InflightState::Pending => {
                    guard = self
                        .cvar
                        .wait(guard)
                        .expect("resident registry inflight condvar poisoned");
                }
                InflightState::Ready(arc) => return Ok(Arc::clone(arc)),
                InflightState::Failed(msg) => return Err(Error::Msg(msg.clone())),
            }
        }
    }

    fn finish_ready(&self, arc: Arc<V>) {
        let mut guard = self
            .state
            .lock()
            .expect("resident registry inflight poisoned");
        *guard = InflightState::Ready(arc);
        self.cvar.notify_all();
    }

    fn finish_failed(&self, msg: String) {
        let mut guard = self
            .state
            .lock()
            .expect("resident registry inflight poisoned");
        if matches!(*guard, InflightState::Pending) {
            *guard = InflightState::Failed(msg);
            self.cvar.notify_all();
        }
    }
}

enum Slot<V> {
    Ready(Weak<V>),
    Loading(Arc<Inflight<V>>),
}

struct RegistryInner<K, V> {
    slots: HashMap<K, Slot<V>>,
    hits: u64,
    misses: u64,
    inflight_waits: u64,
    pruned: u64,
}

impl<K, V> RegistryInner<K, V> {
    fn new() -> Self {
        Self {
            slots: HashMap::new(),
            hits: 0,
            misses: 0,
            inflight_waits: 0,
            pruned: 0,
        }
    }

    fn prune_dead(&mut self) {
        let before = self.slots.len();
        self.slots.retain(|_, slot| match slot {
            Slot::Ready(w) => w.strong_count() > 0,
            Slot::Loading(_) => true,
        });
        self.pruned += (before - self.slots.len()) as u64;
    }

    fn live_count(&self) -> usize {
        self.slots
            .values()
            .filter(|slot| matches!(slot, Slot::Ready(w) if w.strong_count() > 0))
            .count()
    }
}

/// Canonical single-flight `Weak<V>` resident cache keyed by `K`.
pub struct ResidentRegistry<K, V> {
    inner: Mutex<RegistryInner<K, V>>,
}

impl<K, V> Default for ResidentRegistry<K, V>
where
    K: Eq + Hash + Clone,
{
    fn default() -> Self {
        Self::new()
    }
}

struct InflightGuard<'a, K: Eq + Hash + Clone, V> {
    registry: &'a ResidentRegistry<K, V>,
    key: K,
    inflight: Arc<Inflight<V>>,
    completed: bool,
    err_msg: Option<String>,
}

impl<K: Eq + Hash + Clone, V> Drop for InflightGuard<'_, K, V> {
    fn drop(&mut self) {
        if self.completed {
            return;
        }
        {
            let mut inner = self
                .registry
                .inner
                .lock()
                .unwrap_or_else(|e| e.into_inner());
            if let Some(Slot::Loading(cur)) = inner.slots.get(&self.key) {
                if Arc::ptr_eq(cur, &self.inflight) {
                    inner.slots.remove(&self.key);
                }
            }
        }
        let msg = self.err_msg.take().unwrap_or_else(|| {
            "resident registry loader aborted or panicked before completing".to_string()
        });
        self.inflight.finish_failed(msg);
    }
}

impl<K, V> ResidentRegistry<K, V>
where
    K: Eq + Hash + Clone,
{
    /// Create an empty resident registry.
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(RegistryInner::new()),
        }
    }

    /// Return an existing resident `Arc<V>` for `key`, wait single-flight if another thread is
    /// already loading `key`, or execute `loader` once and publish the result under `Weak<V>`.
    ///
    /// Returns `(arc, was_shared_hit)` where `was_shared_hit == true` means this call reused an
    /// existing resident entry or waited on an in-flight peer loader.
    pub fn get_or_try_init<F>(&self, key: K, loader: F) -> Result<(Arc<V>, bool)>
    where
        F: FnOnce() -> Result<V>,
    {
        self.get_or_try_init_arc(key, || loader().map(Arc::new))
    }

    /// Same as [`Self::get_or_try_init`], for loaders that already produce `Arc<V>`.
    pub fn get_or_try_init_arc<F>(&self, key: K, loader: F) -> Result<(Arc<V>, bool)>
    where
        F: FnOnce() -> Result<Arc<V>>,
    {
        let inflight = {
            let mut inner = self.inner.lock().expect("resident registry poisoned");
            if let Some(slot) = inner.slots.get(&key) {
                match slot {
                    Slot::Ready(w) => {
                        if let Some(existing) = w.upgrade() {
                            inner.hits += 1;
                            return Ok((existing, true));
                        }
                    }
                    Slot::Loading(inflight) => {
                        let wait_handle = Arc::clone(inflight);
                        inner.inflight_waits += 1;
                        drop(inner);
                        let arc = wait_handle.wait()?;
                        return Ok((arc, true));
                    }
                }
            }
            inner.prune_dead();
            inner.misses += 1;
            let inflight = Inflight::new();
            inner
                .slots
                .insert(key.clone(), Slot::Loading(Arc::clone(&inflight)));
            inflight
        };

        let mut guard = InflightGuard {
            registry: self,
            key: key.clone(),
            inflight: Arc::clone(&inflight),
            completed: false,
            err_msg: None,
        };

        match loader() {
            Ok(arc) => {
                {
                    let mut inner = self.inner.lock().expect("resident registry poisoned");
                    inner.slots.insert(key, Slot::Ready(Arc::downgrade(&arc)));
                }
                guard.completed = true;
                inflight.finish_ready(Arc::clone(&arc));
                Ok((arc, false))
            }
            Err(err) => {
                guard.err_msg = Some(err.to_string());
                drop(guard);
                Err(err)
            }
        }
    }

    /// Insert or reuse an already-constructed `value` under content-addressed `key`.
    ///
    /// If another live entry already exists under `key`, drops `value` and returns `(existing, true)`.
    pub fn get_or_insert_loaded(&self, key: K, value: V) -> (Arc<V>, bool) {
        let mut inner = self.inner.lock().expect("resident registry poisoned");
        if let Some(Slot::Ready(w)) = inner.slots.get(&key) {
            if let Some(existing) = w.upgrade() {
                inner.hits += 1;
                drop(value);
                return (existing, true);
            }
        }
        inner.prune_dead();
        inner.misses += 1;
        let arc = Arc::new(value);
        inner.slots.insert(key, Slot::Ready(Arc::downgrade(&arc)));
        (arc, false)
    }

    /// Count currently live resident entries (`Weak::strong_count() > 0`).
    pub fn live_count(&self) -> usize {
        self.inner
            .lock()
            .expect("resident registry poisoned")
            .live_count()
    }

    /// Snapshot runtime statistics for diagnostics & tests.
    pub fn stats(&self) -> RegistryStats {
        let inner = self.inner.lock().expect("resident registry poisoned");
        RegistryStats {
            hits: inner.hits,
            misses: inner.misses,
            inflight_waits: inner.inflight_waits,
            live_entries: inner.live_count(),
            pruned: inner.pruned,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Barrier;
    use std::time::Duration;

    #[test]
    fn single_flight_and_weak_pruning() {
        let reg: Arc<ResidentRegistry<String, Vec<u8>>> = Arc::new(ResidentRegistry::new());
        let calls = Arc::new(AtomicUsize::new(0));
        let barrier = Arc::new(Barrier::new(16));

        let mut handles = Vec::with_capacity(16);
        for _ in 0..16 {
            let reg = Arc::clone(&reg);
            let calls = Arc::clone(&calls);
            let barrier = Arc::clone(&barrier);
            handles.push(std::thread::spawn(move || {
                barrier.wait();
                reg.get_or_try_init("bank-0".to_string(), || {
                    calls.fetch_add(1, Ordering::SeqCst);
                    std::thread::sleep(Duration::from_millis(15));
                    Ok(vec![42u8; 64])
                })
                .expect("load must succeed")
            }));
        }

        let results: Vec<(Arc<Vec<u8>>, bool)> =
            handles.into_iter().map(|h| h.join().unwrap()).collect();
        assert_eq!(calls.load(Ordering::SeqCst), 1, "loader must run once");
        for (arc, _) in &results {
            assert!(Arc::ptr_eq(arc, &results[0].0));
        }
        let misses = results.iter().filter(|(_, hit)| !*hit).count();
        assert_eq!(misses, 1);
        assert_eq!(reg.live_count(), 1);
        let st = reg.stats();
        assert_eq!(st.misses, 1);
        assert_eq!(st.inflight_waits + st.hits, 15);

        drop(results);
        assert_eq!(reg.live_count(), 0, "dropping all Arcs must release entry");
    }

    #[test]
    fn loader_error_and_panic_do_not_deadlock_waiters() {
        let reg: Arc<ResidentRegistry<&'static str, usize>> = Arc::new(ResidentRegistry::new());
        let barrier = Arc::new(Barrier::new(2));

        let r1 = Arc::clone(&reg);
        let b1 = Arc::clone(&barrier);
        let t1 = std::thread::spawn(move || {
            b1.wait();
            let _ = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let _ = r1.get_or_try_init("boom", || -> Result<usize> {
                    std::thread::sleep(Duration::from_millis(10));
                    panic!("simulated loader panic");
                });
            }));
        });

        let r2 = Arc::clone(&reg);
        let b2 = Arc::clone(&barrier);
        let t2 = std::thread::spawn(move || {
            b2.wait();
            std::thread::sleep(Duration::from_millis(2));
            r2.get_or_try_init("boom", || Ok(99))
        });

        t1.join().unwrap();
        let _ = t2.join().unwrap();

        // After panic cleanup, a fresh load must succeed cleanly.
        let (val, hit) = reg.get_or_try_init("boom", || Ok(777)).unwrap();
        assert!(!hit);
        assert_eq!(*val, 777);
    }
}
