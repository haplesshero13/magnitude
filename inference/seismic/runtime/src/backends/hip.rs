//! The HIP backend's composition: a native-only opened AMD ROCm/HIP device
//! with no Seismic-IR planned compiler target, storage behind the shared
//! allocation core, and CUDA-parity native graph/stream execution.

use crate::devices::OpenError;
use crate::driver::{self, Allocation, AllocationLimits, Storage};
use crate::memory::DeviceStores;
use seismic_compiler::errors::ExecutionError;
use seismic_compiler::executable::DeviceService as _;
use seismic_compiler::prepared::DeviceIdentity;
use seismic_topology::{Contract, ExecutorSelector};
use std::any::Any;
use std::sync::Arc;

/// Largest alignment an allocation may request.
const MAX_ALLOCATION_ALIGNMENT: u64 = 4096;

/// An opened HIP device: the service, its device info, and the stores its
/// storage kinds lie in.
pub(crate) struct HipOpened {
    identity: DeviceIdentity,
    service: seismic_hip::Device,
    info: seismic_hip::HipDeviceInfo,
    memory: Arc<DeviceStores>,
}

impl HipOpened {
    pub(super) fn open(
        uuid: [u8; 16],
        selector: ExecutorSelector,
        memory: Arc<DeviceStores>,
    ) -> Result<Self, OpenError> {
        let mut ordinal = None;
        for index in 0..seismic_hip::device_count().map_err(OpenError::Backend)? {
            if seismic_hip::describe(index).map_err(OpenError::Backend)?.uuid == uuid {
                ordinal = Some(index);
                break;
            }
        }
        let ordinal = ordinal.ok_or(OpenError::IdentityChanged(selector))?;
        let stores = seismic_hip::HipStores {
            device: memory.store(Contract::DeviceOnly),
            host: memory.host_store(),
        };
        let seismic_hip::OpenedHip { service, info } =
            seismic_hip::open(ordinal, stores).map_err(OpenError::Backend)?;
        Ok(Self {
            identity: driver::fresh_device_identity(),
            service,
            info,
            memory,
        })
    }

    pub(crate) fn identity(&self) -> DeviceIdentity {
        self.identity
    }

    pub(crate) fn service(&self) -> &seismic_hip::Device {
        &self.service
    }

    pub(crate) fn info(&self) -> &seismic_hip::HipDeviceInfo {
        &self.info
    }

    pub(crate) fn allocate_contract(
        &self,
        charge: crate::memory::AllocationCharge<'_>,
        bytes: u64,
        alignment: u64,
        access: Option<Arc<driver::AccessGroup>>,
    ) -> Result<Arc<Allocation>, ExecutionError> {
        let crate::memory::AllocationCharge { entry, kinds } = charge;
        driver::allocate_in(
            self.allocation_limits(),
            &self.memory,
            bytes,
            alignment,
            access,
            || {
                let mut last_error = None;
                for &kind in kinds {
                    match self.service.allocate(kind, bytes, alignment, entry) {
                        Ok(buffer) => {
                            let storage: Box<dyn Storage> = Box::new(HipStorage {
                                service: self.service.clone(),
                                buffer: Arc::new(buffer),
                            });
                            return Ok((kind, storage));
                        }
                        Err(err) if err.capacity_refusal().is_some() => {
                            last_error = Some(err);
                        }
                        Err(err) => return Err(err),
                    }
                }
                Err(last_error.unwrap_or_else(|| {
                    ExecutionError::AllocationFailed("no HIP storage kind available".into())
                }))
            },
        )
    }

    pub(crate) fn allocate_block(
        &self,
        kinds: &[u32],
        bytes: u64,
        entry: &Arc<dyn crate::memory::Entry>,
        access: Arc<driver::AccessGroup>,
        fill: seismic_memory::SlabFill,
    ) -> Result<Arc<Allocation>, ExecutionError> {
        self.allocation_limits().admit_bytes(bytes)?;
        let (last, earlier) = kinds
            .split_last()
            .expect("a pool's store has a kind its contract places in");
        for &kind in earlier {
            match self.service.allocate_block(kind, bytes, entry, fill) {
                Ok(buffer) => {
                    return Ok(Allocation::new_in(
                        driver::fresh_allocation_identity(),
                        bytes,
                        self.memory.path_of(kind),
                        Box::new(HipStorage {
                            service: self.service.clone(),
                            buffer: Arc::new(buffer),
                        }),
                        Some(access),
                    ));
                }
                Err(ref err) if err.capacity_refusal().is_some() => continue,
                Err(err) => return Err(err),
            }
        }
        let kind = *last;
        let buffer = self.service.allocate_block(kind, bytes, entry, fill)?;
        Ok(Allocation::new_in(
            driver::fresh_allocation_identity(),
            bytes,
            self.memory.path_of(kind),
            Box::new(HipStorage {
                service: self.service.clone(),
                buffer: Arc::new(buffer),
            }),
            Some(access),
        ))
    }

    fn allocation_limits(&self) -> AllocationLimits {
        AllocationLimits {
            max_allocation_bytes: self.info.max_allocation_bytes,
            max_allocation_alignment: MAX_ALLOCATION_ALIGNMENT,
        }
    }
}

/// Storage of one HIP buffer.
struct HipStorage {
    service: seismic_hip::Device,
    buffer: Arc<seismic_hip::Buffer>,
}

impl Storage for HipStorage {
    fn read(&self, offset: u64, into: &mut [u8]) -> Result<(), ExecutionError> {
        self.service.read(&self.buffer, offset, into)
    }

    fn write(&self, offset: u64, bytes: &[u8]) -> Result<(), ExecutionError> {
        self.service.write(&self.buffer, offset, bytes)
    }

    fn as_any(&self) -> &dyn Any {
        self
    }

    fn host_address(&self) -> Option<std::ptr::NonNull<u8>> {
        self.service.host_address(&self.buffer)
    }
}

/// The device address of byte `offset` of a HIP allocation.
pub(crate) fn hip_address(allocation: &Allocation, offset: u64) -> u64 {
    hip_buffer(allocation).pointer() + offset
}

/// The HIP buffer of an allocation of a HIP device.
pub(crate) fn hip_buffer(allocation: &Allocation) -> &seismic_hip::Buffer {
    &allocation
        .storage()
        .as_any()
        .downcast_ref::<HipStorage>()
        .unwrap_or_else(|| {
            panic!("Tensor allocation backend invariant violated after successful WrongDevice validation")
        })
        .buffer
}
