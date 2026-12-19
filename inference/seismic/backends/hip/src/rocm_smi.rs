//! Lightweight Linux DRM/sysfs VRAM observer for AMD ROCm GPUs, replacing NVML.
//!
//! Reads device-wide VRAM totals and live usage from
//! `/sys/class/drm/card*/device/mem_info_vram_{total,used}` matched by PCI
//! domain/bus/device address (`PCI_SLOT_NAME` in `uevent`), and per-process
//! VRAM footprint from `/proc/<pid>/fdinfo/*` (`drm-memory-vram:`) when
//! available, falling back cleanly to [`ProcessFootprint::Unobserved`] when
//! unreadable.

use seismic_native_target::process::{ProcessFootprint, ProcessId};
use std::path::PathBuf;

/// One device-wide VRAM sample read from Linux DRM sysfs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct MemorySample {
    pub total: u64,
    pub used: u64,
    pub free: u64,
}

/// Handle to one AMD GPU's sysfs DRM device directory.
#[derive(Clone, Debug)]
pub(crate) struct RocmSmiDevice {
    sysfs_device: PathBuf,
}

impl RocmSmiDevice {
    /// Locate the `/sys/class/drm/card*/device` directory whose PCI slot matches
    /// `[domain, bus, device]` (`dddd:bb:dd.0`).
    #[cfg(target_os = "linux")]
    pub fn open_pci(pci: [u32; 3]) -> Option<Self> {
        let wanted = format!("{:04x}:{:02x}:{:02x}.", pci[0], pci[1], pci[2]);
        let entries = std::fs::read_dir("/sys/class/drm").ok()?;
        for entry in entries.flatten() {
            let name = entry.file_name();
            let name = name.to_string_lossy();
            if !name.starts_with("card") || name.contains('-') {
                continue;
            }
            let device_dir = entry.path().join("device");
            let uevent = std::fs::read_to_string(device_dir.join("uevent")).ok();
            let Some(uevent) = uevent else { continue };
            let matches_pci = uevent.lines().any(|line| {
                line.strip_prefix("PCI_SLOT_NAME=")
                    .is_some_and(|slot| slot.to_ascii_lowercase().starts_with(&wanted))
            });
            if matches_pci && device_dir.join("mem_info_vram_total").is_file() {
                return Some(Self {
                    sysfs_device: device_dir,
                });
            }
        }
        None
    }

    #[cfg(not(target_os = "linux"))]
    pub fn open_pci(_pci: [u32; 3]) -> Option<Self> {
        None
    }

    /// Read device-wide VRAM total, used, and free bytes from sysfs.
    pub fn sample(&self) -> Option<MemorySample> {
        let total: u64 = std::fs::read_to_string(self.sysfs_device.join("mem_info_vram_total"))
            .ok()?
            .trim()
            .parse()
            .ok()?;
        let used: u64 = std::fs::read_to_string(self.sysfs_device.join("mem_info_vram_used"))
            .ok()?
            .trim()
            .parse()
            .ok()?;
        Some(MemorySample {
            total,
            used,
            free: total.saturating_sub(used),
        })
    }
}

/// Read per-process VRAM bytes for `pid` on the DRM device at `pci` from
/// `/proc/<pid>/fdinfo/*` (`drm-pdev:` + `drm-memory-vram:`). Deduplicates
/// shared `drm-client-id:` entries so multiple fds to the same DRM client are
/// counted once.
#[cfg(target_os = "linux")]
fn proc_fdinfo_vram_bytes(pid: u32, pci: [u32; 3]) -> Option<u64> {
    let wanted_prefix = format!("{:04x}:{:02x}:{:02x}.", pci[0], pci[1], pci[2]);
    let fdinfo_dir = format!("/proc/{pid}/fdinfo");
    let entries = std::fs::read_dir(&fdinfo_dir).ok()?;
    let mut seen_clients = std::collections::HashSet::<String>::new();
    let mut total_bytes = 0u64;
    let mut observed = false;

    for entry in entries.flatten() {
        let Ok(content) = std::fs::read_to_string(entry.path()) else {
            continue;
        };
        let mut pdev: Option<&str> = None;
        let mut client_id: Option<&str> = None;
        let mut vram_bytes: Option<u64> = None;

        for line in content.lines() {
            if let Some(v) = line.strip_prefix("drm-pdev:") {
                pdev = Some(v.trim());
            } else if let Some(v) = line.strip_prefix("drm-client-id:") {
                client_id = Some(v.trim());
            } else if let Some(v) = line.strip_prefix("drm-memory-vram:") {
                vram_bytes = parse_fdinfo_bytes(v.trim());
            }
        }

        let Some(pdev) = pdev else { continue };
        if !pdev.to_ascii_lowercase().starts_with(&wanted_prefix) {
            continue;
        }
        let Some(bytes) = vram_bytes else { continue };
        if let Some(cid) = client_id {
            if !seen_clients.insert(cid.to_owned()) {
                continue;
            }
        }
        total_bytes = total_bytes.saturating_add(bytes);
        observed = true;
    }

    observed.then_some(total_bytes)
}

#[cfg(target_os = "linux")]
fn parse_fdinfo_bytes(text: &str) -> Option<u64> {
    let mut parts = text.split_whitespace();
    let value: u64 = parts.next()?.parse().ok()?;
    let unit = parts.next().unwrap_or("");
    let multiplier = match unit {
        "" | "B" => 1,
        "KiB" | "kB" => 1024,
        "MiB" | "MB" => 1024 * 1024,
        "GiB" | "GB" => 1024 * 1024 * 1024,
        _ => return None,
    };
    value.checked_mul(multiplier)
}

/// What `process` holds on the AMD GPU identified by `uuid`, via Linux DRM
/// `fdinfo` when the device can be matched to a PCI slot, or
/// [`ProcessFootprint::Unobserved`] otherwise.
pub(crate) fn process_footprint(process: ProcessId, uuid: [u8; 16]) -> ProcessFootprint {
    #[cfg(target_os = "linux")]
    {
        let Ok(count) = crate::device_count() else {
            return ProcessFootprint::Unobserved;
        };
        for ordinal in 0..count {
            if let Ok(desc) = crate::describe(ordinal) {
                if desc.uuid == uuid {
                    return match proc_fdinfo_vram_bytes(process.get(), desc.pci) {
                        Some(bytes) => ProcessFootprint::Observed(bytes),
                        None => ProcessFootprint::Unobserved,
                    };
                }
            }
        }
        ProcessFootprint::Unobserved
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = (process, uuid);
        ProcessFootprint::Unobserved
    }
}

/// What this process's context holds on the device at `pci`, when readable.
pub(crate) fn context_bytes(pci: [u32; 3]) -> Result<u64, String> {
    #[cfg(target_os = "linux")]
    {
        proc_fdinfo_vram_bytes(std::process::id(), pci)
            .ok_or_else(|| "AMD DRM fdinfo per-process VRAM is unavailable".to_owned())
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = pci;
        Err("AMD DRM fdinfo is unavailable on non-Linux hosts".to_owned())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(target_os = "linux")]
    #[test]
    fn parse_fdinfo_bytes_handles_units() {
        assert_eq!(parse_fdinfo_bytes("4096 KiB"), Some(4096 * 1024));
        assert_eq!(parse_fdinfo_bytes("128 MiB"), Some(128 * 1024 * 1024));
        assert_eq!(parse_fdinfo_bytes("2 GiB"), Some(2 * 1024 * 1024 * 1024));
        assert_eq!(parse_fdinfo_bytes("512 B"), Some(512));
        assert_eq!(parse_fdinfo_bytes("invalid"), None);
    }

    #[test]
    fn unknown_uuid_is_unobserved() {
        let uuid = *b"no-such-hip-dev!";
        assert_eq!(
            process_footprint(ProcessId::current(), uuid),
            ProcessFootprint::Unobserved
        );
    }
}
