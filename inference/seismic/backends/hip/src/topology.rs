//! The HIP backend's description of its devices in the topology's terms
//! (`seismic_topology::HipReport`): the memory it allocates, as kinds.

use seismic_lang::registry::BackendName;
use seismic_topology::{
    Diagnostic, DiagnosticSource, HipMemory, HipPeerReport, HipReport, HostNode, HostReads,
    KindMemory, KindReport, PciLocation, Reach,
};
use std::collections::HashMap;
use std::sync::{Mutex, OnceLock};

/// Device memory (`hipMalloc`).
pub const DEVICE_KIND: u32 = 0;
/// Pinned host memory (`hipHostMalloc`).
pub const PINNED_KIND: u32 = 1;

/// The kinds HIP allocates: device memory, which the host cannot map directly,
/// and pinned host memory.
pub fn kinds() -> Vec<KindReport> {
    let kind = |id, name: &str, reach, memory| KindReport {
        id,
        name: name.into(),
        reach,
        memory,
    };
    vec![
        kind(
            DEVICE_KIND,
            "device memory",
            Reach::Device,
            KindMemory::DeviceMemory,
        ),
        kind(
            PINNED_KIND,
            "pinned host memory",
            Reach::Mapped {
                reads: HostReads::Cached,
            },
            KindMemory::HostRam,
        ),
    ]
}

/// Every HIP device's report, paired with its PCI bus location; what cannot be
/// read, as `diagnostics`.
pub fn describe(diagnostics: &mut Vec<Diagnostic>) -> Vec<(HipReport, Option<PciLocation>)> {
    let diagnostic = |message: String| Diagnostic {
        source: DiagnosticSource::Backend(BackendName::Hip),
        message,
    };
    tracing::debug!("querying HIP device count");
    let count = match crate::device_count() {
        Ok(0) => {
            tracing::debug!("no HIP devices reported");
            diagnostics.push(Diagnostic::no_device(BackendName::Hip));
            return Vec::new();
        }
        Ok(count) => {
            tracing::debug!(count, "enumerating HIP devices");
            count
        }
        Err(error) => {
            tracing::debug!(%error, "HIP device count query failed");
            diagnostics.push(diagnostic(error.to_string()));
            return Vec::new();
        }
    };
    let mut described = Vec::new();
    for ordinal in 0..count {
        tracing::debug!(ordinal, "describing HIP device");
        match crate::describe(ordinal) {
            Ok(descriptor) => {
                tracing::debug!(
                    ordinal,
                    name = %descriptor.name,
                    gcn_arch = %descriptor.gcn_arch_name,
                    compute_capability = %descriptor.compute_capability,
                    driver_api = %descriptor.driver_api,
                    integrated = descriptor.integrated,
                    "described HIP device"
                );
                described.push(descriptor);
            }
            Err(error) => {
                tracing::debug!(ordinal, %error, "failed to describe HIP device");
                diagnostics.push(diagnostic(format!("device ordinal {ordinal}: {error}")));
            }
        }
    }
    let driver = crate::driver::Driver::load().ok();
    let mut reports = Vec::new();
    for descriptor in &described {
        let (ordinal, uuid) = (descriptor.ordinal, descriptor.uuid);
        let [domain, bus, device] = descriptor.pci;
        let admission = descriptor.admission().map_err(|error| error.to_string());
        match &admission {
            Ok(()) => {
                tracing::debug!(
                    ordinal,
                    name = %descriptor.name,
                    gcn_arch = %descriptor.gcn_arch_name,
                    driver_api = %descriptor.driver_api,
                    "HIP device admitted"
                );
            }
            Err(reason) => {
                tracing::warn!(
                    ordinal,
                    name = %descriptor.name,
                    gcn_arch = %descriptor.gcn_arch_name,
                    driver_api = %descriptor.driver_api,
                    reason = %reason,
                    "HIP device rejected during admission"
                );
            }
        }
        let memory = hip_memory(
            descriptor.memory_is_host(),
            &admission,
            uuid,
            || {
                crate::open::usable_memory_report(ordinal, uuid)
                    .map_err(|error| error.to_string())
            },
            |message| diagnostics.push(diagnostic(format!("device ordinal {ordinal}: {message}"))),
        );
        let peers = driver
            .as_deref()
            .map(|driver| {
                probe_peers(driver, descriptor, &described, |message| {
                    diagnostics.push(diagnostic(message))
                })
            })
            .unwrap_or_default();
        reports.push((
            HipReport {
                uuid,
                luid: descriptor.luid,
                name: descriptor.name.clone(),
                driver: format!("rocm hip {}", descriptor.driver_api),
                admission,
                total: descriptor.total_memory_bytes,
                max_allocation: crate::max_allocation_bytes(descriptor.total_memory_bytes),
                allocation_granularity: descriptor.allocation_granularity,
                integrated: descriptor.integrated,
                prefers_direct_prefill: descriptor.prefers_direct_prefill(),
                l2: (descriptor.l2_cache_bytes > 0).then_some(descriptor.l2_cache_bytes),
                host_node: HostNode::Any,
                memory,
                kinds: kinds(),
                properties: Some(seismic_lang::device::DeviceProperties::Hip(
                    descriptor.properties,
                )),
                peers,
            },
            Some(PciLocation {
                domain,
                bus,
                device,
            }),
        ));
    }
    tracing::debug!(device_count = reports.len(), "described HIP topology");
    reports
}

/// Probe pairwise P2P capabilities from `source` to every other discovered HIP
/// device using `hipDeviceCanAccessPeer` and `hipDeviceGetP2PAttribute`.
fn probe_peers(
    driver: &crate::driver::Driver,
    source: &crate::DeviceDescriptor,
    all: &[crate::DeviceDescriptor],
    mut on_warning: impl FnMut(String),
) -> Vec<HipPeerReport> {
    // Verified `hipDeviceP2PAttr` values from `/opt/rocm/include/hip/hip_runtime_api.h`.
    const P2P_PERFORMANCE_RANK: std::ffi::c_int = 0;
    const P2P_NATIVE_ATOMIC_SUPPORTED: std::ffi::c_int = 2;

    let Ok(src_ord) = std::ffi::c_int::try_from(source.ordinal) else {
        return Vec::new();
    };
    let mut peers = Vec::with_capacity(all.len().saturating_sub(1));
    for target in all {
        if target.ordinal == source.ordinal {
            continue;
        }
        let Ok(dst_ord) = std::ffi::c_int::try_from(target.ordinal) else {
            continue;
        };
        let can_access_peer = match driver.can_access_peer(src_ord, dst_ord) {
            Ok(can) => can,
            Err(error) => {
                on_warning(format!(
                    "peer query {}->{}: {error}",
                    source.ordinal, target.ordinal
                ));
                false
            }
        };
        let (native_atomic_supported, performance_rank) = if can_access_peer {
            let atomic = driver
                .p2p_attribute(P2P_NATIVE_ATOMIC_SUPPORTED, src_ord, dst_ord)
                .ok()
                .flatten()
                .is_some_and(|v| v != 0);
            let rank = driver
                .p2p_attribute(P2P_PERFORMANCE_RANK, src_ord, dst_ord)
                .ok()
                .flatten();
            (atomic, rank)
        } else {
            (false, None)
        };
        peers.push(HipPeerReport {
            peer_uuid: target.uuid,
            can_access_peer,
            native_atomic_supported,
            performance_rank,
        });
    }
    peers
}

fn hip_memory(
    memory_is_host: bool,
    admission: &Result<(), String>,
    uuid: [u8; 16],
    read_usable: impl FnOnce() -> Result<(u64, Option<String>), String>,
    mut on_warning: impl FnMut(String),
) -> HipMemory {
    if memory_is_host {
        return HipMemory::Host;
    }
    let usable = match admission {
        Ok(()) => usable_at_first_read(uuid, read_usable).map(|(bytes, warning)| {
            if let Some(message) = warning {
                on_warning(message);
            }
            bytes
        }),
        Err(reason) => Err(reason.clone()),
    };
    HipMemory::Own { usable }
}

fn usable_at_first_read(
    uuid: [u8; 16],
    read: impl FnOnce() -> Result<(u64, Option<String>), String>,
) -> Result<(u64, Option<String>), String> {
    static USABLE: OnceLock<Mutex<HashMap<[u8; 16], (u64, Option<String>)>>> = OnceLock::new();
    let mut usable = USABLE
        .get_or_init(Mutex::default)
        .lock()
        .expect("the usable-memory registry lock is never poisoned");
    if let Some(entry) = usable.get(&uuid) {
        return Ok(entry.clone());
    }
    let entry = read()?;
    usable.insert(uuid, entry.clone());
    Ok(entry)
}

#[cfg(test)]
mod tests {
    use super::{hip_memory, usable_at_first_read};
    use seismic_topology::HipMemory;

    #[test]
    fn unadmitted_device_skips_usable_memory_read() {
        let mut probed = false;
        let reason = "HIPRTC is unavailable".to_owned();
        let memory = hip_memory(
            false,
            &Err(reason.clone()),
            [0x5a; 16],
            || {
                probed = true;
                Ok((8 << 30, None))
            },
            |_| panic!("unexpected warning"),
        );
        assert!(!probed, "unadmitted device must not create a HIP context");
        assert!(matches!(memory, HipMemory::Own { usable: Err(ref err) } if err == &reason));
    }

    #[test]
    fn usable_memory_is_kept_for_the_process_and_a_failure_is_not() {
        let uuid = [0xa6; 16];
        let busy = || Err("busy".to_owned());
        assert_eq!(usable_at_first_read(uuid, busy), Err("busy".to_owned()));
        assert_eq!(
            usable_at_first_read(uuid, || Ok((6 << 30, None))),
            Ok((6 << 30, None))
        );
        assert_eq!(
            usable_at_first_read(uuid, || Ok((1 << 30, None))),
            Ok((6 << 30, None))
        );
    }
}
