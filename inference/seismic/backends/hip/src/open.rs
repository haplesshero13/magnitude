//! HIP backend composition over one exact native context and stream.

use crate::{Device, Hip, HipDeviceInfo, HipPrograms, HipStores};
use seismic_compiler::errors::{ExecutionError, TargetError};
use seismic_compiler::evaluation::AnalyticalEvaluationContext;

pub struct OpenedHip {
    pub service: Device,
    pub info: HipDeviceInfo,
}

/// Open HIP device `ordinal`, charging driver-owned allocations to `stores`'
/// own entries.
pub fn open(ordinal: u32, stores: HipStores) -> Result<OpenedHip, TargetError> {
    crate::profile::describe(ordinal)?.admission()?;
    let service = Device::open(ordinal, stores)?;
    let info = crate::profile::device_info_for_opened(ordinal)?;
    Ok(OpenedHip { service, info })
}

/// The device memory this process can use for its own work: the device's total
/// VRAM less this process's initial HIP context footprint when readable via
/// Linux DRM `fdinfo`, falling back to physical `hipMemGetInfo().total_bytes`
/// (never momentary `free_bytes`, which competing processes lower at startup).
pub fn usable_memory_bytes(ordinal: u32, uuid: [u8; 16]) -> Result<u64, ExecutionError> {
    usable_memory_report(ordinal, uuid).map(|(bytes, _)| bytes)
}

pub(crate) fn usable_memory_report(
    ordinal: u32,
    _uuid: [u8; 16],
) -> Result<(u64, Option<String>), ExecutionError> {
    let descriptor = crate::profile::describe(ordinal)
        .map_err(|error| ExecutionError::SubmissionFailed(error.to_string()))?;
    let driver = crate::driver::Driver::load().map_err(ExecutionError::SubmissionFailed)?;
    let fresh = !driver
        .primary_context_active(ordinal as std::ffi::c_int)
        .map_err(|error| ExecutionError::SubmissionFailed(error.to_string()))?;
    let smi = fresh.then(|| crate::rocm_smi::RocmSmiDevice::open_pci(descriptor.pci));
    let context = context(ordinal)?;
    let info = crate::executor::memory_info(&context)?;
    let free = info.free_bytes;
    let total = info.total_bytes;
    let mut fallback = None;
    let accounting = match smi {
        None => None,
        Some(None) => {
            fallback = Some(
                "AMD DRM sysfs VRAM metrics are unavailable; using physical hipMemGetInfo total bytes"
                    .to_owned(),
            );
            None
        }
        Some(Some(smi)) => match smi.sample() {
            None => {
                fallback = Some(
                    "AMD DRM sysfs VRAM read failed; using physical hipMemGetInfo total bytes"
                        .to_owned(),
                );
                None
            }
            Some(sample) => match crate::rocm_smi::context_bytes(descriptor.pci) {
                Ok(context_bytes) => Some(DeviceAccounting {
                    total: sample.total,
                    reserved: 0,
                    context: context_bytes,
                }),
                Err(error) => {
                    fallback = Some(format!(
                        "{error}; using DRM physical VRAM capacity"
                    ));
                    Some(DeviceAccounting {
                        total: sample.total,
                        reserved: 0,
                        context: 0,
                    })
                }
            },
        },
    };
    drop(context);
    if let Some(reason) = &fallback {
        tracing::warn!(ordinal, reason = %reason, "HIP usable memory query fell back to physical capacity");
    }
    let smi_usable = accounting.map(|accounting| usable_capacity(free, total, Some(accounting)));
    let usable = seismic_topology::resolve(
        &[("DRM/sysfs", &|| smi_usable)],
        "hipMemGetInfo",
        || usable_capacity(free, total, None),
    )
    .0;
    Ok((usable, fallback))
}

fn context(ordinal: u32) -> Result<std::sync::Arc<crate::driver::Context>, ExecutionError> {
    let driver = crate::driver::Driver::load().map_err(ExecutionError::SubmissionFailed)?;
    let ordinal = std::ffi::c_int::try_from(ordinal).map_err(|_| {
        ExecutionError::SubmissionFailed("HIP device ordinal exceeds driver ABI".into())
    })?;
    crate::driver::Context::retain(driver, ordinal)
        .map_err(|error| ExecutionError::SubmissionFailed(error.to_string()))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct DeviceAccounting {
    total: u64,
    reserved: u64,
    context: u64,
}

fn usable_capacity(
    free_with_context: u64,
    total_bytes: u64,
    accounting: Option<DeviceAccounting>,
) -> u64 {
    let Some(accounting) = accounting else {
        return total_bytes.max(free_with_context);
    };
    accounting
        .total
        .saturating_sub(accounting.reserved)
        .saturating_sub(accounting.context)
        .max(free_with_context)
}

/// The analytical evaluation context of `service`, its probe kernels formed
/// through `programs`.
pub fn open_analytical(
    service: &Device,
    device: std::sync::Arc<seismic_native_target::DeviceDescription<Hip>>,
    programs: &HipPrograms,
) -> Result<AnalyticalEvaluationContext<Hip>, TargetError> {
    crate::profile::profile_for_opened(service, device, programs)
}

#[cfg(test)]
mod tests {
    use super::{usable_capacity, DeviceAccounting};

    const MIB: u64 = 1 << 20;

    #[test]
    fn capacity_is_total_less_context() {
        let r9700 = DeviceAccounting {
            total: 32_624 * MIB,
            reserved: 0,
            context: 128 * MIB,
        };
        assert_eq!(
            usable_capacity(30_000 * MIB, 32_624 * MIB, Some(r9700)),
            (32_624 - 128) * MIB
        );
    }

    #[test]
    fn without_accounting_physical_total_stands() {
        assert_eq!(
            usable_capacity(12_000 * MIB, 32_624 * MIB, None),
            32_624 * MIB
        );
    }
}
