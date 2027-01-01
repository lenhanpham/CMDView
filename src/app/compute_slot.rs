//! Thread-safe slot publishing an initialized compute device (or unavailability reason) to jobs.

use std::sync::{Arc, Condvar, Mutex};
use std::time::{Duration, Instant};

#[cfg(feature = "gpu")]
pub(crate) use crate::gpu::compute::device::ComputeDevice;

/// Zero-sized placeholder used when compiled without the `gpu` feature.
#[cfg(not(feature = "gpu"))]
#[derive(Debug)]
pub(crate) struct NoDevice;

#[cfg(not(feature = "gpu"))]
pub(crate) type ComputeDevice = NoDevice;

/// Selected execution source for volumetric compute evaluation.
#[derive(Debug, PartialEq, Eq)]
pub(crate) enum ComputeSource {
    SharedRenderer,
    Headless,
    Cpu(&'static str),
}

/// Decide the compute execution source from preference, renderer tier, feature flag, and crash lock.
/// When the crash lock is present, CPU compute is forced for every preference until explicitly reset.
pub(crate) fn decide_compute_source(
    pref: crate::app::settings::ComputePreference,
    renderer_tier_a: bool,
    gpu_feature: bool,
    lock_present: bool,
) -> ComputeSource {
    use crate::app::settings::ComputePreference;
    if !gpu_feature {
        return ComputeSource::Cpu("built without GPU support");
    }
    if lock_present {
        return ComputeSource::Cpu(
            "disabled after previous GPU compute crash (Reset in Settings or --reset-gpu-compute)",
        );
    }
    match pref {
        ComputePreference::Cpu => ComputeSource::Cpu("user selected CPU"),
        ComputePreference::Auto | ComputePreference::Gpu => {
            if renderer_tier_a {
                ComputeSource::SharedRenderer
            } else {
                ComputeSource::Headless
            }
        }
    }
}

/// Current initialization state of the compute device slot.
#[allow(dead_code)]
pub(crate) enum ComputeStatus {
    Pending,
    Ready(Arc<ComputeDevice>),
    Unavailable(String),
}

/// Shared synchronization slot allowing job threads to wait briefly for async compute init.
/// The generation counter lives inside the same mutex as `ComputeStatus` so generation bumps
/// and conditional background updates are atomic.
#[derive(Clone)]
pub(crate) struct ComputeSlot {
    inner: Arc<(Mutex<(u64, ComputeStatus)>, Condvar)>,
    #[cfg(test)]
    force_ready: Arc<std::sync::atomic::AtomicBool>,
}

#[allow(dead_code)]
impl ComputeSlot {
    pub(crate) fn new_unavailable(reason: &str) -> Self {
        Self {
            inner: Arc::new((
                Mutex::new((1, ComputeStatus::Unavailable(reason.to_string()))),
                Condvar::new(),
            )),
            #[cfg(test)]
            force_ready: Arc::new(std::sync::atomic::AtomicBool::new(false)),
        }
    }

    pub(crate) fn generation(&self) -> u64 {
        let (lock, _) = &*self.inner;
        lock.lock().ok().map_or(0, |g| g.0)
    }

    pub(crate) fn set_pending_next_gen(&self) -> u64 {
        let (lock, cv) = &*self.inner;
        let Ok(mut guard) = lock.lock() else {
            return 0;
        };
        guard.0 = guard.0.wrapping_add(1).max(1);
        guard.1 = ComputeStatus::Pending;
        let gen_id = guard.0;
        cv.notify_all();
        gen_id
    }

    pub(crate) fn set_ready_next_gen(&self, device: Arc<ComputeDevice>) -> u64 {
        let (lock, cv) = &*self.inner;
        let Ok(mut guard) = lock.lock() else {
            return 0;
        };
        guard.0 = guard.0.wrapping_add(1).max(1);
        guard.1 = ComputeStatus::Ready(device);
        let gen_id = guard.0;
        cv.notify_all();
        gen_id
    }

    pub(crate) fn set_unavailable_next_gen(&self, reason: String) -> u64 {
        let (lock, cv) = &*self.inner;
        let Ok(mut guard) = lock.lock() else {
            return 0;
        };
        guard.0 = guard.0.wrapping_add(1).max(1);
        guard.1 = ComputeStatus::Unavailable(reason);
        let gen_id = guard.0;
        cv.notify_all();
        gen_id
    }

    pub(crate) fn set_ready_if_gen(&self, expected_gen: u64, device: Arc<ComputeDevice>) -> bool {
        let (lock, cv) = &*self.inner;
        let Ok(mut guard) = lock.lock() else {
            return false;
        };
        if guard.0 != expected_gen {
            return false;
        }
        guard.1 = ComputeStatus::Ready(device);
        cv.notify_all();
        true
    }

    pub(crate) fn set_unavailable_if_gen(&self, expected_gen: u64, reason: String) -> bool {
        let (lock, cv) = &*self.inner;
        let Ok(mut guard) = lock.lock() else {
            return false;
        };
        if guard.0 != expected_gen {
            return false;
        }
        guard.1 = ComputeStatus::Unavailable(reason);
        cv.notify_all();
        true
    }

    pub(crate) fn set_pending(&self) {
        let _ = self.set_pending_next_gen();
    }

    pub(crate) fn set_ready(&self, device: Arc<ComputeDevice>) {
        let _ = self.set_ready_next_gen(device);
    }

    pub(crate) fn set_unavailable(&self, reason: String) {
        let _ = self.set_unavailable_next_gen(reason);
    }

    pub(crate) fn wait_ready(&self, timeout: Duration) -> Option<Arc<ComputeDevice>> {
        let deadline = Instant::now() + timeout;
        let (lock, cv) = &*self.inner;
        let mut guard = lock.lock().ok()?;
        loop {
            match &guard.1 {
                ComputeStatus::Ready(dev) => return Some(Arc::clone(dev)),
                ComputeStatus::Unavailable(_) => return None,
                ComputeStatus::Pending => {
                    let now = Instant::now();
                    if now >= deadline {
                        return None;
                    }
                    let rem = deadline.saturating_duration_since(now);
                    let (next_guard, wait_res) = cv.wait_timeout(guard, rem).ok()?;
                    guard = next_guard;
                    if wait_res.timed_out() && matches!(guard.1, ComputeStatus::Pending) {
                        return None;
                    }
                }
            }
        }
    }

    /// Non-blocking check for whether compute is considered ready for automatic jobs.
    pub(crate) fn is_ready(&self) -> bool {
        #[cfg(test)]
        if self.force_ready.load(std::sync::atomic::Ordering::Relaxed) {
            return true;
        }
        let (lock, _) = &*self.inner;
        matches!(
            lock.lock().ok().as_deref().map(|(_, s)| s),
            Some(ComputeStatus::Ready(_))
        )
    }

    /// Test helper to report `is_ready() == true` while `wait_ready()` still routes to CPU.
    #[cfg(test)]
    pub(crate) fn set_force_ready(&self, ready: bool) {
        self.force_ready
            .store(ready, std::sync::atomic::Ordering::Relaxed);
    }

    /// Non-blocking snapshot of the currently ready compute device, if any.
    pub(crate) fn current_device(&self) -> Option<Arc<ComputeDevice>> {
        let (lock, _) = &*self.inner;
        match lock.lock().ok().as_deref().map(|(_, s)| s) {
            Some(ComputeStatus::Ready(dev)) => Some(Arc::clone(dev)),
            _ => None,
        }
    }

    pub(crate) fn status_text(&self) -> String {
        let (lock, _) = &*self.inner;
        match lock.lock().ok().as_deref().map(|(_, s)| s) {
            Some(ComputeStatus::Pending) => "Initializing GPU compute...".into(),
            Some(ComputeStatus::Ready(dev)) => {
                #[cfg(feature = "gpu")]
                {
                    format_ready_compute_status(
                        &dev.adapter_name,
                        dev.backend_label(),
                        dev.shared_with_renderer,
                    )
                }
                #[cfg(not(feature = "gpu"))]
                {
                    let _ = dev;
                    "CPU (built without GPU support)".into()
                }
            }
            Some(ComputeStatus::Unavailable(reason)) => format!("CPU ({reason})"),
            None => "CPU (compute status lock poisoned)".into(),
        }
    }
}

#[cfg_attr(not(any(feature = "gpu", test)), allow(dead_code))]
pub(crate) fn format_ready_compute_status(
    adapter_name: &str,
    backend_label: &str,
    shared_with_renderer: bool,
) -> String {
    let mode = if shared_with_renderer {
        "shared"
    } else {
        "headless"
    };
    format!("{adapter_name} (GPU, {backend_label}, {mode})")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slot_wait_ready_times_out_then_returns_none() {
        let s = ComputeSlot::new_unavailable("x");
        s.set_pending();
        let t = Instant::now();
        assert!(s.wait_ready(Duration::from_millis(50)).is_none());
        assert!(t.elapsed() >= Duration::from_millis(45));
    }

    #[test]
    fn slot_unavailable_returns_immediately() {
        let s = ComputeSlot::new_unavailable("built without GPU support");
        assert!(s.wait_ready(Duration::from_secs(5)).is_none());
        assert!(s.status_text().contains("without GPU"));
    }

    #[test]
    fn slot_wait_ready_wakes_on_unavailable() {
        let s = ComputeSlot::new_unavailable("x");
        s.set_pending();
        let s2 = s.clone();
        let h = std::thread::spawn(move || {
            std::thread::sleep(Duration::from_millis(20));
            s2.set_unavailable("init failed".into());
        });
        let t = Instant::now();
        assert!(s.wait_ready(Duration::from_secs(5)).is_none());
        assert!(t.elapsed() < Duration::from_secs(2));
        assert!(s.status_text().contains("init failed"));
        let _ = h.join();
    }

    #[test]
    fn compute_source_policy_table() {
        use crate::app::settings::ComputePreference::*;
        assert_eq!(
            decide_compute_source(Auto, true, true, false),
            ComputeSource::SharedRenderer
        );
        assert_eq!(
            decide_compute_source(Auto, false, true, false),
            ComputeSource::Headless
        );
        assert_eq!(
            decide_compute_source(Gpu, false, true, false),
            ComputeSource::Headless
        );
        assert!(matches!(
            decide_compute_source(Auto, true, true, true),
            ComputeSource::Cpu(_)
        ));
        assert!(matches!(
            decide_compute_source(Gpu, false, true, true),
            ComputeSource::Cpu(r) if r.contains("previous GPU compute crash")
        ));
        assert!(matches!(
            decide_compute_source(Cpu, true, true, false),
            ComputeSource::Cpu(_)
        ));
        assert!(matches!(
            decide_compute_source(Gpu, true, false, false),
            ComputeSource::Cpu(_)
        ));
    }

    #[test]
    fn stale_generation_updates_are_rejected() {
        let s = ComputeSlot::new_unavailable("init");
        let stale_gen = s.set_pending_next_gen();
        let next_gen = s.set_unavailable_next_gen("user selected CPU".into());
        assert_ne!(stale_gen, next_gen);
        assert!(!s.set_unavailable_if_gen(stale_gen, "stale err".into()));
        assert!(s.status_text().contains("user selected CPU"));

        let pending_gen = s.set_pending_next_gen();
        assert!(!s.set_unavailable_if_gen(next_gen, "old gen".into()));
        assert_eq!(s.status_text(), "Initializing GPU compute...");
        assert!(s.set_unavailable_if_gen(pending_gen, "panicked".into()));
        assert!(s.status_text().contains("panicked"));

        #[cfg(not(feature = "gpu"))]
        {
            let g1 = s.set_pending_next_gen();
            let g2 = s.set_unavailable_next_gen("switched".into());
            assert!(!s.set_ready_if_gen(g1, Arc::new(NoDevice)));
            assert!(s.status_text().contains("switched"));
            assert!(s.set_ready_if_gen(g2, Arc::new(NoDevice)));
        }

        #[cfg(feature = "gpu")]
        {
            let allow_sw = crate::app::settings::env_allow_software_gpu();
            if let Ok(dev) = ComputeDevice::open_headless(allow_sw) {
                let g1 = s.set_pending_next_gen();
                let g2 = s.set_unavailable_next_gen("switched".into());
                assert!(!s.set_ready_if_gen(g1, Arc::clone(&dev)));
                assert!(s.current_device().is_none());
                assert!(s.set_ready_if_gen(g2, dev));
                assert!(s.current_device().is_some());
            }
        }
    }

    #[test]
    fn info_compute_line_includes_backend() {
        let vk_line = format!("Compute: {}", format_ready_compute_status("Radeon Vega 8", "Vulkan", true));
        assert!(vk_line.contains("Compute: Radeon Vega 8"));
        assert!(vk_line.contains("Vulkan"));
        assert!(vk_line.contains("shared"));

        let dx_fxc = format!("Compute: {}", format_ready_compute_status("Adapter X", "DX12/FXC", false));
        assert!(dx_fxc.contains("DX12/FXC"));
        assert!(dx_fxc.contains("headless"));

        let dx_dxc = format!("Compute: {}", format_ready_compute_status("Adapter X", "DX12/DXC", true));
        assert!(dx_dxc.contains("DX12/DXC"));
        assert!(dx_dxc.contains("shared"));

        #[cfg(feature = "gpu")]
        {
            let allow_sw = crate::app::settings::env_allow_software_gpu();
            if let Ok(dev) = ComputeDevice::open_headless(allow_sw) {
                let slot = ComputeSlot::new_unavailable("init");
                slot.set_ready(Arc::clone(&dev));
                let status = slot.status_text();
                assert!(
                    status.contains(dev.backend_label()),
                    "ComputeSlot::status_text() `{status}` must include backend `{}`",
                    dev.backend_label()
                );
            }
        }
    }
}
