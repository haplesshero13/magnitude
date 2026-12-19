//! Host blocks a HIP device reads in place over its PCIe/xGMI link: one plain
//! host allocation each ([`HostBlock`]), backed whole and registered whole via
//! `hipHostRegister`, unregistered on drop before returning pages to the OS.

use crate::driver::{Context, DriverError};
use seismic_compiler::errors::{ExecutionError, RefusalReading};
use seismic_memory::entry::{Backed, Entry, Wiring};
use seismic_memory::{HostBlock, PageSize};
use std::ffi::{c_int, c_uint, c_void};
use std::mem::ManuallyDrop;
use std::sync::Arc;

/// `hipHostRegisterPortable | hipHostRegisterMapped`.
const HOST_REGISTER: c_uint = 1 | 2;

/// `hipDeviceAttributeCanUseHostPointerForRegisteredMem` = 4 (verified on ROCm 10.2).
const HOST_POINTER: c_int = 4;

fn host_allocation_error(bytes: u64, failure: seismic_memory::AllocationFailure) -> ExecutionError {
    match failure {
        seismic_memory::AllocationFailure::OutOfMemory => ExecutionError::DeviceRefused {
            required: bytes,
            reading: RefusalReading::Host,
        },
        other => ExecutionError::AllocationFailed(format!("host block pages: {other}")),
    }
}

pub(crate) struct RegisteredBlock(Backed<Registered>);

impl std::ops::Deref for RegisteredBlock {
    type Target = Registered;

    fn deref(&self) -> &Registered {
        &self.0
    }
}

pub(crate) struct Registered {
    block: ManuallyDrop<HostBlock>,
    device: u64,
    context: Arc<Context>,
}

impl RegisteredBlock {
    pub fn new(
        context: &Arc<Context>,
        entry: &Arc<dyn Entry>,
        bytes: u64,
    ) -> Result<Self, ExecutionError> {
        let granule = seismic_memory::registration_granule()
            .map_err(|error| host_allocation_error(bytes, error))?;
        let whole = bytes
            .max(1)
            .checked_next_multiple_of(granule)
            .ok_or_else(|| {
                host_allocation_error(bytes, seismic_memory::AllocationFailure::Unrepresentable)
            })?;
        let whole_usize = usize::try_from(whole).map_err(|_| {
            host_allocation_error(bytes, seismic_memory::AllocationFailure::Unrepresentable)
        })?;
        let failed = |error: DriverError| {
            crate::executor::allocation_error(whole, || RefusalReading::Host)(error)
        };
        Backed::take(entry, whole, Wiring::Wired, |_| {
            let block = HostBlock::allocate(whole, PageSize::Large)
                .map_err(|error| host_allocation_error(whole, error))?;
            assert_eq!(
                block.bytes() as u64,
                whole,
                "invariant violated: a block of whole registration granules is that many bytes"
            );
            let driver = &context.driver;
            let _current = context.enter().map_err(failed)?;
            let base: *mut c_void = block.base().as_ptr().cast();
            {
                let _changing = context.changing_memory();
                unsafe {
                    driver.check(
                        (driver.host_register)(base, whole_usize, HOST_REGISTER),
                        "host register",
                    )
                }
                .map_err(failed)?;
            }
            context.record_registered_host_bytes(whole);
            let mut registered = Registered {
                block: ManuallyDrop::new(block),
                device: 0,
                context: context.clone(),
            };
            registered.device =
                if driver.attribute(HOST_POINTER, context.ordinal()).unwrap_or(0) != 0 {
                    base as u64
                } else {
                    let mut device = 0u64;
                    unsafe {
                        driver.check(
                            (driver.host_device_pointer)(&mut device, base, 0),
                            "host device pointer",
                        )
                    }
                    .map_err(failed)?;
                    device
                };
            Ok::<_, ExecutionError>(registered)
        })
        .map(Self)
    }
}

impl Registered {
    pub fn device(&self) -> u64 {
        self.device
    }

    pub fn host(&self) -> std::ptr::NonNull<u8> {
        self.block.base()
    }

    pub fn bytes(&self) -> usize {
        self.block.bytes()
    }
}

fn try_unregister(context: &Context, base: *mut c_void) -> bool {
    let Ok(_current) = context.enter() else {
        tracing::warn!(
            "HIP registered host block drop: failed to enter context; skipping unregistration and leaking host pages"
        );
        return false;
    };
    let _changing = context.changing_memory();
    let driver = &context.driver;
    if let Err(error) = unsafe { driver.check((driver.host_unregister)(base), "host unregister") } {
        tracing::warn!("HIP registered host block drop: {error}; leaking host pages");
        return false;
    }
    true
}

unsafe fn drop_block_if_unregistered<T>(block: &mut ManuallyDrop<T>, unregistered: bool) {
    if unregistered {
        unsafe {
            ManuallyDrop::drop(block);
        }
    }
}

impl Drop for Registered {
    fn drop(&mut self) {
        let bytes = self.block.bytes() as u64;
        let unregistered = try_unregister(&self.context, self.block.base().as_ptr().cast());
        if unregistered {
            self.context.release_registered_host_bytes(bytes);
        }
        unsafe {
            drop_block_if_unregistered(&mut self.block, unregistered);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{drop_block_if_unregistered, host_allocation_error};
    use seismic_compiler::errors::{ExecutionError, RefusalReading};
    use seismic_memory::AllocationFailure;
    use std::mem::ManuallyDrop;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;

    struct DropCounter(Arc<AtomicUsize>);

    impl Drop for DropCounter {
        fn drop(&mut self) {
            self.0.fetch_add(1, Ordering::SeqCst);
        }
    }

    #[test]
    fn host_oom_maps_to_device_refused() {
        let error = host_allocation_error(4 << 20, AllocationFailure::OutOfMemory);
        assert!(error.capacity_refusal().is_some(), "{error:?}");
        assert!(matches!(
            error,
            ExecutionError::DeviceRefused {
                required,
                reading: RefusalReading::Host,
            } if required == (4 << 20)
        ));
    }

    #[test]
    fn drop_block_only_drops_when_unregistered() {
        let drops = Arc::new(AtomicUsize::new(0));
        let mut failed = ManuallyDrop::new(DropCounter(drops.clone()));
        unsafe { drop_block_if_unregistered(&mut failed, false) };
        assert_eq!(drops.load(Ordering::SeqCst), 0);

        let mut succeeded = ManuallyDrop::new(DropCounter(drops.clone()));
        unsafe { drop_block_if_unregistered(&mut succeeded, true) };
        assert_eq!(drops.load(Ordering::SeqCst), 1);
    }
}
