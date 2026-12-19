//! HIP opened-device acquisition and descriptor queries.
//!
//! Device-wide legality and numerical specs form `DeviceDescription<Hip>`;
//! fixed service probes on the production context/stream form its separately
//! identity-bound `ExecutionProfile`.

use crate::capability;
use crate::driver::{Allocation, Context, Driver, DriverError, Event, Stream};
use crate::hiprtc;
use crate::{
    Hip, HipPrograms, SERVICE_ATOMIC, SERVICE_BARRIER, SERVICE_GLOBAL_READ, SERVICE_GLOBAL_WRITE,
    SERVICE_INSTRUCTION, SERVICE_MATRIX, SERVICE_REPACK, SERVICE_SHARED_READ,
    SERVICE_SHARED_WRITE, SERVICE_SUBGROUP,
};
use seismic_compiler::errors::TargetError;
use seismic_compiler::target::{
    assemble_device_description, DiscoveredTarget, ExecutionProfileParts,
};
use seismic_estimator::{
    AnalyticalService, CompositionQualificationCase, CompositionQualificationParts, CoreService,
    DurationInterval, FactProvenance, MeasurementBatch, MeasurementSeries,
    ProfileAcquisitionMetrics, ResourceTopology, ServiceAccuracyClass, ServiceClassId,
    ServiceCorrelationId, ServiceCurve, ServiceCurveRegime, ServiceDefinition,
    ServiceQualificationDomain,
};
use seismic_ir::kernel::Kernel;
use seismic_ir::physical_target::{
    DataTypeSupport, KernelAbiAllocation, KernelAbiAllocationRole, KernelAbiFootprint,
    KernelAbiLayout, KernelAbiModel, KernelWordLayout, LocalRealization, LocalRealizationPolicy,
    NumericalEnvironment, TargetLimits, VectorSupport,
};
use seismic_lang::intrinsics::MathOp;
use seismic_lang::registry::{self, BackendName};
use seismic_lang::types::DType;
use seismic_native_target::CompatibilityIdentity;
use sha2::{Digest, Sha256};
use std::collections::BTreeSet;
use std::ffi::{c_int, CStr};
use std::fmt;
use std::sync::Arc;
use std::time::Instant;

const SERVICE_SUBMISSION: ServiceClassId = ServiceClassId::new("core.submission");
const SERVICE_COPY: ServiceClassId = ServiceClassId::new("core.copy");
const SERVICE_FILL: ServiceClassId = ServiceClassId::new("core.fill");
const SERVICE_SCALAR_READ: ServiceClassId = ServiceClassId::new("core.scalar-read");
const SERVICE_ALLOCATION_INSTANCE: ServiceClassId =
    ServiceClassId::new("core.allocation-instance");
const SERVICE_TENSOR_PUBLICATION: ServiceClassId = ServiceClassId::new("core.tensor-publication");

/// Revision of the HIP backend implementation.
pub const BACKEND_REVISION: &str = "seismic-hip-v1";

/// HIP kernels receive one pointer to the backend's canonical device-side
/// launch frame; every interface table is reached through that pointer.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HipKernelAbi;

impl KernelAbiModel<Hip> for HipKernelAbi {
    fn layout(&self, kernel: &Kernel<Hip>) -> KernelAbiLayout {
        let interface = kernel.interface();
        let words = u64::from(KernelWordLayout::for_kernel(kernel).total);
        let bytes = |words: u64| {
            words
                .checked_mul(8)
                .expect("closed HIP ABI allocation size overflows u64")
        };
        let allocations = vec![
            KernelAbiAllocation {
                role: KernelAbiAllocationRole::BufferTable,
                bytes: bytes(
                    u64::try_from(interface.bindings.len())
                        .expect("closed HIP binding inventory exceeds u64"),
                )
                .max(8),
                alignment: 8,
            },
            KernelAbiAllocation {
                role: KernelAbiAllocationRole::WordTable,
                bytes: bytes(words),
                alignment: 8,
            },
            KernelAbiAllocation {
                role: KernelAbiAllocationRole::ScalarResults,
                bytes: bytes(
                    u64::try_from(interface.result_slots.len())
                        .expect("closed HIP result inventory exceeds u64"),
                )
                .max(8),
                alignment: 8,
            },
            KernelAbiAllocation {
                role: KernelAbiAllocationRole::LaunchFrame,
                bytes: 5 * 8,
                alignment: 8,
            },
        ];
        KernelAbiLayout {
            footprint: KernelAbiFootprint {
                bytes: 8,
                alignment: 8,
            },
            allocations,
        }
    }
}

/// HSA kernarg segment budget accepted by AMD ROCm HIP launches.
const KERNEL_PARAMETER_BYTES: u64 = 4_096;

/// Per-device HIP launch limits queried once from driver attributes, shared by
/// target discovery and direct launch validation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct DeviceLaunchLimits {
    pub(crate) max_grid: [u64; 3],
    pub(crate) max_block: [u64; 3],
    pub(crate) max_shared_bytes: u64,
    pub(crate) max_param_bytes: u64,
}

impl DeviceLaunchLimits {
    pub(crate) fn query(driver: &Driver, ordinal: c_int) -> Result<Self, TargetError> {
        let unsigned = |key: i32| -> Result<u64, TargetError> {
            let value = driver.attribute(key, ordinal).map_err(unavailable)?;
            u32::try_from(value).map(u64::from).map_err(|_| {
                TargetError::UnsupportedDevice(format!("device attribute {key} reports {value}"))
            })
        };
        let max_shared = unsigned(attr::MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)
            .or_else(|_| unsigned(attr::MAX_SHARED_MEMORY_PER_BLOCK))?;
        Ok(Self {
            max_grid: [
                unsigned(attr::MAX_GRID_DIM_X)?,
                unsigned(attr::MAX_GRID_DIM_Y)?,
                unsigned(attr::MAX_GRID_DIM_Z)?,
            ],
            max_block: [
                unsigned(attr::MAX_BLOCK_DIM_X)?,
                unsigned(attr::MAX_BLOCK_DIM_Y)?,
                unsigned(attr::MAX_BLOCK_DIM_Z)?,
            ],
            max_shared_bytes: max_shared,
            max_param_bytes: KERNEL_PARAMETER_BYTES,
        })
    }
}

const LOCAL_BYTES_PER_THREAD: u64 = 512 * 1024;
/// Per-thread VGPR ceiling on AMD RDNA3/RDNA4/CDNA architectures.
const MAX_REGISTERS_PER_THREAD: u64 = 256;
pub const CODEGEN_REGISTERS_PER_THREAD: u32 = 64;
const ALLOCATION_ALIGNMENT: u64 = 256;

/// A HIP/GCN compute capability (`major.minor`, e.g. `12.0` for `gfx1201`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ComputeCapability {
    pub major: u16,
    pub minor: u16,
}

impl ComputeCapability {
    /// Minimum admitted AMD architecture generation (gfx9xx CDNA / RDNA).
    pub const MINIMUM: Self = Self { major: 9, minor: 0 };

    pub const fn architecture(self) -> u32 {
        self.major as u32 * 10 + self.minor as u32
    }
}

impl fmt::Display for ComputeCapability {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}.{}", self.major, self.minor)
    }
}

/// The integer returned by `hipDriverGetVersion`, encoded by ROCm as
/// `major * 10_000_000 + minor * 100_000 + patch` (e.g. `71726434` = `7.17.26434`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct DriverApiVersion(pub u32);

impl DriverApiVersion {
    pub fn major(self) -> u32 {
        if self.0 >= 10_000_000 {
            self.0 / 10_000_000
        } else {
            self.0 / 1000
        }
    }

    pub fn minor(self) -> u32 {
        if self.0 >= 10_000_000 {
            (self.0 % 10_000_000) / 100_000
        } else {
            (self.0 % 1000) / 10
        }
    }

    pub fn patch(self) -> u32 {
        if self.0 >= 10_000_000 {
            self.0 % 100_000
        } else {
            self.0 % 10
        }
    }
}

impl fmt::Display for DriverApiVersion {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.0 >= 10_000_000 {
            write!(f, "{}.{}.{}", self.major(), self.minor(), self.patch())
        } else {
            write!(f, "{}.{}", self.major(), self.minor())
        }
    }
}

fn admit_device(
    ordinal: u32,
    name: &str,
    gcn_arch_name: &str,
    compute_capability: ComputeCapability,
) -> Result<(), TargetError> {
    if compute_capability < ComputeCapability::MINIMUM {
        return Err(TargetError::UnsupportedDevice(format!(
            "{name}: HIP compute capability {compute_capability} is below {}",
            ComputeCapability::MINIMUM
        )));
    }
    if gcn_arch_name.is_empty() {
        return Err(TargetError::UnsupportedDevice(format!(
            "{name}: HIP device reported an empty gcnArchName"
        )));
    }
    hiprtc::formation(gcn_arch_name).map_err(|error| match error {
        hiprtc::HiprtcError::Unavailable(reason) => {
            TargetError::DeviceUnavailable(format!("HIPRTC is unavailable: {reason}"))
        }
        hiprtc::HiprtcError::UnsupportedArchitecture { .. } => {
            TargetError::UnsupportedDevice(format!("{name}: {error}"))
        }
        other => TargetError::DeviceUnavailable(other.to_string()),
    })?;
    crate::graph_cost::probe_graph_support(ordinal, gcn_arch_name).map_err(|error| match error {
        crate::graph_cost::GraphSupportError::MissingSymbol(symbol) => {
            TargetError::UnsupportedDriver(format!(
                "{name}: HIP driver lacks required graph entry point `{symbol}`"
            ))
        }
        crate::graph_cost::GraphSupportError::Unsupported(driver_error) => {
            TargetError::UnsupportedDriver(format!(
                "{name}: HIP driver does not support required HIP graph operations ({driver_error})"
            ))
        }
        crate::graph_cost::GraphSupportError::ProbeFailed(detail) => {
            TargetError::UnsupportedDriver(format!(
                "{name}: HIP graph support probe failed: {detail}"
            ))
        }
        crate::graph_cost::GraphSupportError::Busy(detail) => TargetError::DeviceBusy(detail),
    })?;
    Ok(())
}

/// Everything HIP knows about one opened device before planning.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct HipDeviceInfo {
    pub device_ordinal: u32,
    /// Offload architecture string reported by `hipGetDevicePropertiesR0600`
    /// (for example `"gfx1201"` on Radeon AI PRO R9700).
    pub gcn_arch_name: String,
    pub compute_capability: ComputeCapability,
    pub driver_api: DriverApiVersion,
    pub properties: Properties,
    pub codegen_registers_per_thread: u32,
    pub global_memory_bytes: u64,
    pub max_allocation_bytes: u64,
    pub kernel_parameter_bytes: u64,
}

pub use seismic_lang::device::hip::Properties;

struct Attributes {
    multiprocessor_count: u64,
    warp_size: u64,
    max_threads_per_block: u64,
    max_threads_per_multiprocessor: u64,
    max_shared_memory_per_block: u64,
    max_shared_memory_per_multiprocessor: u64,
    max_grid_dim_x: u64,
    max_grid_dim_y: u64,
    max_grid_dim_z: u64,
    l2_cache_size: u64,
    cooperative_launch: bool,
    fp4_mma: bool,
    max_registers_per_block: u64,
}

impl seismic_lang::device::hip::Queries for Attributes {
    fn multiprocessor_count(&self) -> Option<u64> {
        Some(self.multiprocessor_count)
    }
    fn warp_size(&self) -> Option<u64> {
        Some(self.warp_size)
    }
    fn max_threads_per_block(&self) -> Option<u64> {
        Some(self.max_threads_per_block)
    }
    fn max_threads_per_multiprocessor(&self) -> Option<u64> {
        Some(self.max_threads_per_multiprocessor)
    }
    fn max_shared_memory_per_block(&self) -> Option<u64> {
        Some(self.max_shared_memory_per_block)
    }
    fn max_shared_memory_per_multiprocessor(&self) -> Option<u64> {
        Some(self.max_shared_memory_per_multiprocessor)
    }
    fn max_grid_dim_x(&self) -> Option<u64> {
        Some(self.max_grid_dim_x)
    }
    fn max_grid_dim_y(&self) -> Option<u64> {
        Some(self.max_grid_dim_y)
    }
    fn max_grid_dim_z(&self) -> Option<u64> {
        Some(self.max_grid_dim_z)
    }
    fn l2_cache_size(&self) -> Option<u64> {
        Some(self.l2_cache_size)
    }
    fn cooperative_launch(&self) -> Option<bool> {
        Some(self.cooperative_launch)
    }
    fn fp4_mma(&self) -> Option<bool> {
        Some(self.fp4_mma)
    }
    fn max_registers_per_thread(&self) -> Option<u64> {
        Some(MAX_REGISTERS_PER_THREAD)
    }
    fn max_registers_per_block(&self) -> Option<u64> {
        Some(self.max_registers_per_block)
    }
}

/// Verified `hipDeviceAttribute_t` keys from `/opt/rocm/include/hip/hip_runtime_api.h`.
mod attr {
    pub const COOPERATIVE_LAUNCH: i32 = 10;
    pub const INTEGRATED: i32 = 16;
    pub const L2_CACHE_SIZE: i32 = 19;
    pub const COMPUTE_CAPABILITY_MAJOR: i32 = 23;
    pub const MAX_BLOCK_DIM_X: i32 = 26;
    pub const MAX_BLOCK_DIM_Y: i32 = 27;
    pub const MAX_BLOCK_DIM_Z: i32 = 28;
    pub const MAX_GRID_DIM_X: i32 = 29;
    pub const MAX_GRID_DIM_Y: i32 = 30;
    pub const MAX_GRID_DIM_Z: i32 = 31;
    pub const MAX_THREADS_PER_BLOCK: i32 = 56;
    pub const MAX_THREADS_PER_MULTIPROCESSOR: i32 = 57;
    pub const COMPUTE_CAPABILITY_MINOR: i32 = 61;
    pub const MULTIPROCESSOR_COUNT: i32 = 63;
    pub const PCI_BUS_ID: i32 = 67;
    pub const PCI_DEVICE_ID: i32 = 68;
    pub const PCI_DOMAIN_ID: i32 = 69;
    pub const MAX_REGISTERS_PER_BLOCK: i32 = 71;
    pub const MAX_SHARED_MEMORY_PER_BLOCK: i32 = 74;
    pub const MAX_SHARED_MEMORY_PER_BLOCK_OPTIN: i32 = 75;
    pub const MAX_SHARED_MEMORY_PER_MULTIPROCESSOR: i32 = 76;
    pub const WARP_SIZE: i32 = 87;
}

fn unavailable(error: DriverError) -> TargetError {
    match error.is_busy() {
        true => TargetError::DeviceBusy(error.to_string()),
        false => TargetError::DeviceUnavailable(error.to_string()),
    }
}

/// The single-allocation limit of a HIP device.
pub fn max_allocation_bytes(total_memory_bytes: u64) -> u64 {
    total_memory_bytes
}

/// Cheap unopened HIP device identity, as discovery reads it.
#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct DeviceDescriptor {
    pub ordinal: u32,
    pub uuid: [u8; 16],
    pub name: String,
    pub gcn_arch_name: String,
    pub total_memory_bytes: u64,
    pub allocation_granularity: u64,
    pub integrated: bool,
    pub l2_cache_bytes: u64,
    pub driver_api: DriverApiVersion,
    pub compute_capability: ComputeCapability,
    pub luid: Option<[u8; 8]>,
    pub pci: [u32; 3],
    pub properties: Properties,
}

impl DeviceDescriptor {
    pub fn admission(&self) -> Result<(), TargetError> {
        admit_device(
            self.ordinal,
            &self.name,
            &self.gcn_arch_name,
            self.compute_capability,
        )
    }

    pub fn memory_is_host(&self) -> bool {
        self.integrated
    }

    pub fn prefers_direct_prefill(&self) -> bool {
        false
    }
}

fn read_compute_capability(
    driver: &Driver,
    device: c_int,
) -> Result<ComputeCapability, TargetError> {
    let unsigned = |key: i32| -> Result<u16, TargetError> {
        let value = driver.attribute(key, device).map_err(unavailable)?;
        u16::try_from(value).map_err(|_| {
            TargetError::UnsupportedDevice(format!("device attribute {key} reports {value}"))
        })
    };
    Ok(ComputeCapability {
        major: unsigned(attr::COMPUTE_CAPABILITY_MAJOR)?,
        minor: unsigned(attr::COMPUTE_CAPABILITY_MINOR)?,
    })
}

/// Number of HIP devices the driver reports.
pub fn device_count() -> Result<u32, TargetError> {
    let driver = Driver::load().map_err(TargetError::DeviceUnavailable)?;
    let mut count = 0;
    unsafe {
        driver
            .check((driver.device_count)(&mut count), "device count")
            .map_err(unavailable)?;
    }
    u32::try_from(count)
        .map_err(|_| TargetError::DeviceUnavailable(format!("driver reports {count} devices")))
}

fn decode_device_name(buffer: &mut [std::ffi::c_char]) -> String {
    let Some(last) = buffer.last_mut() else {
        return String::new();
    };
    *last = 0;
    unsafe { CStr::from_ptr(buffer.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

/// Synthesize a deterministic fallback UUID from PCI location + name if
/// `hipDeviceGetUuid` is unavailable.
fn fallback_uuid(pci: [u32; 3], name: &str) -> [u8; 16] {
    let mut digest = Sha256::new();
    digest.update(b"seismic-hip-fallback-uuid-v1");
    for part in pci {
        digest.update(part.to_le_bytes());
    }
    digest.update(name.as_bytes());
    let hash = digest.finalize();
    let mut uuid = [0u8; 16];
    uuid.copy_from_slice(&hash[..16]);
    uuid
}

pub fn describe(ordinal: u32) -> Result<DeviceDescriptor, TargetError> {
    let driver = Driver::load().map_err(TargetError::DeviceUnavailable)?;
    let ordinal_c = c_int::try_from(ordinal).map_err(|_| {
        TargetError::DeviceUnavailable(format!("ordinal {ordinal} exceeds the driver ABI"))
    })?;
    let mut handle = 0;
    let mut name = [0 as std::ffi::c_char; 256];
    let mut memory = 0usize;
    let mut version = 0;
    unsafe {
        driver
            .check((driver.device_get)(&mut handle, ordinal_c), "device selection")
            .map_err(unavailable)?;
        driver
            .check((driver.driver_version)(&mut version), "driver version")
            .map_err(unavailable)?;
        driver
            .check(
                (driver.device_name)(name.as_mut_ptr(), name.len() as c_int, handle),
                "device name",
            )
            .map_err(unavailable)?;
        driver
            .check(
                (driver.device_total_memory)(&mut memory, handle),
                "total device memory",
            )
            .map_err(unavailable)?;
    }
    let decoded_name = decode_device_name(&mut name);
    let pci_attr = |key: c_int| {
        let value = driver.attribute(key, handle).map_err(unavailable)?;
        u32::try_from(value).map_err(|_| {
            TargetError::DeviceUnavailable(format!("PCI attribute {key} of {value}"))
        })
    };
    let pci = [
        pci_attr(attr::PCI_DOMAIN_ID)?,
        pci_attr(attr::PCI_BUS_ID)?,
        pci_attr(attr::PCI_DEVICE_ID)?,
    ];
    let uuid = if let Some(device_uuid) = driver.device_uuid {
        let mut uuid = [0u8; 16];
        match driver.check(unsafe { device_uuid(&mut uuid, handle) }, "device UUID") {
            Ok(()) => uuid,
            Err(_) => fallback_uuid(pci, &decoded_name),
        }
    } else {
        fallback_uuid(pci, &decoded_name)
    };
    let integrated = driver
        .attribute(attr::INTEGRATED, handle)
        .map_err(unavailable)?
        != 0;
    let gcn_arch_name = driver.gcn_arch_name(ordinal_c).map_err(unavailable)?;
    Ok(DeviceDescriptor {
        ordinal,
        uuid,
        name: decoded_name,
        gcn_arch_name,
        total_memory_bytes: memory as u64,
        allocation_granularity: crate::driver::device_granularity(&driver, handle)
            .map_err(unavailable)?,
        integrated,
        l2_cache_bytes: u64::try_from(
            driver
                .attribute(attr::L2_CACHE_SIZE, handle)
                .map_err(unavailable)?,
        )
        .map_err(|_| TargetError::DeviceUnavailable("negative L2 cache size".into()))?,
        driver_api: DriverApiVersion(u32::try_from(version).map_err(|_| {
            TargetError::UnsupportedDriver(format!("driver API version {version}"))
        })?),
        compute_capability: read_compute_capability(&driver, handle)?,
        luid: None,
        pci,
        properties: read_properties(&driver, handle)?,
    })
}

fn read_properties(driver: &Driver, handle: c_int) -> Result<Properties, TargetError> {
    let unsigned = |key: c_int| -> Result<u32, TargetError> {
        let value = driver.attribute(key, handle).map_err(unavailable)?;
        u32::try_from(value).map_err(|_| {
            TargetError::UnsupportedDevice(format!("device attribute {key} reports {value}"))
        })
    };
    let shared_per_block = unsigned(attr::MAX_SHARED_MEMORY_PER_BLOCK_OPTIN)
        .or_else(|_| unsigned(attr::MAX_SHARED_MEMORY_PER_BLOCK))?;
    Ok(seismic_lang::device::hip::describe(
        &Attributes {
            multiprocessor_count: u64::from(unsigned(attr::MULTIPROCESSOR_COUNT)?),
            warp_size: u64::from(unsigned(attr::WARP_SIZE)?),
            max_threads_per_block: u64::from(unsigned(attr::MAX_THREADS_PER_BLOCK)?),
            max_threads_per_multiprocessor: u64::from(unsigned(
                attr::MAX_THREADS_PER_MULTIPROCESSOR,
            )?),
            max_shared_memory_per_block: u64::from(shared_per_block),
            max_shared_memory_per_multiprocessor: u64::from(unsigned(
                attr::MAX_SHARED_MEMORY_PER_MULTIPROCESSOR,
            )?),
            max_grid_dim_x: u64::from(unsigned(attr::MAX_GRID_DIM_X)?),
            max_grid_dim_y: u64::from(unsigned(attr::MAX_GRID_DIM_Y)?),
            max_grid_dim_z: u64::from(unsigned(attr::MAX_GRID_DIM_Z)?),
            l2_cache_size: u64::from(unsigned(attr::L2_CACHE_SIZE)?),
            cooperative_launch: unsigned(attr::COOPERATIVE_LAUNCH)? == 1,
            // RDNA4 (gfx1201) exposes FP8/BF16/FP16 WMMA; native FP4 WMMA is
            // not part of RDNA4 ISA.
            fp4_mma: false,
            max_registers_per_block: u64::from(unsigned(attr::MAX_REGISTERS_PER_BLOCK)?),
        },
        &Default::default(),
    )
    .expect("every HIP property's source is an attribute the driver reports"))
}

pub(crate) fn device_info_for_opened(ordinal: u32) -> Result<HipDeviceInfo, TargetError> {
    let descriptor = describe(ordinal)?;
    let global_memory_bytes = descriptor.total_memory_bytes;
    Ok(HipDeviceInfo {
        device_ordinal: ordinal,
        gcn_arch_name: descriptor.gcn_arch_name,
        compute_capability: descriptor.compute_capability,
        driver_api: descriptor.driver_api,
        properties: descriptor.properties,
        codegen_registers_per_thread: CODEGEN_REGISTERS_PER_THREAD,
        global_memory_bytes,
        max_allocation_bytes: max_allocation_bytes(global_memory_bytes),
        kernel_parameter_bytes: KERNEL_PARAMETER_BYTES,
    })
}

pub(crate) fn discover(ordinal: u32) -> Result<DiscoveredTarget<Hip>, TargetError> {
    let driver = Driver::load().map_err(TargetError::DeviceUnavailable)?;
    let ordinal_c = c_int::try_from(ordinal).map_err(|_| {
        TargetError::DeviceUnavailable(format!("ordinal {ordinal} exceeds the driver ABI"))
    })?;
    let mut handle = 0;
    unsafe {
        driver
            .check((driver.device_get)(&mut handle, ordinal_c), "device selection")
            .map_err(unavailable)?;
    }
    let unsigned = |key: i32| -> Result<u32, TargetError> {
        let value = driver.attribute(key, handle).map_err(unavailable)?;
        u32::try_from(value).map_err(|_| {
            TargetError::UnsupportedDevice(format!("device attribute {key} reports {value}"))
        })
    };
    let mut name = [0 as std::ffi::c_char; 256];
    let mut version = 0;
    let mut memory = 0usize;
    unsafe {
        driver
            .check(
                (driver.device_name)(name.as_mut_ptr(), name.len() as c_int, handle),
                "device name",
            )
            .map_err(unavailable)?;
        driver
            .check((driver.driver_version)(&mut version), "driver version")
            .map_err(unavailable)?;
        driver
            .check(
                (driver.device_total_memory)(&mut memory, handle),
                "total device memory",
            )
            .map_err(unavailable)?;
    }
    let hardware = decode_device_name(&mut name);
    let gcn_arch_name = driver.gcn_arch_name(ordinal_c).map_err(unavailable)?;
    let compute_capability = read_compute_capability(&driver, handle)?;
    let driver_api = DriverApiVersion(u32::try_from(version).map_err(|_| {
        TargetError::UnsupportedDriver(format!("driver API version {version}"))
    })?);
    admit_device(ordinal, &hardware, &gcn_arch_name, compute_capability)?;
    let properties = read_properties(&driver, handle)?;
    let global_memory_bytes = memory as u64;
    let specs = HipDeviceInfo {
        device_ordinal: ordinal,
        gcn_arch_name: gcn_arch_name.clone(),
        compute_capability,
        driver_api,
        properties,
        codegen_registers_per_thread: CODEGEN_REGISTERS_PER_THREAD,
        global_memory_bytes,
        max_allocation_bytes: max_allocation_bytes(global_memory_bytes),
        kernel_parameter_bytes: KERNEL_PARAMETER_BYTES,
    };
    let limits = TargetLimits {
        max_workgroup_size: [
            u64::from(unsigned(attr::MAX_BLOCK_DIM_X)?),
            u64::from(unsigned(attr::MAX_BLOCK_DIM_Y)?),
            u64::from(unsigned(attr::MAX_BLOCK_DIM_Z)?),
        ],
        max_workgroup_threads: properties.max_group_threads.get(),
        max_grid: [
            u64::from(unsigned(attr::MAX_GRID_DIM_X)?),
            u64::from(unsigned(attr::MAX_GRID_DIM_Y)?),
            u64::from(unsigned(attr::MAX_GRID_DIM_Z)?),
        ],
        max_workgroup_bytes: properties.shared_bytes_per_group.get(),
        participant_local_bytes: Some(LOCAL_BYTES_PER_THREAD),
        max_bindings: u32::try_from(KERNEL_PARAMETER_BYTES / 8).map_err(|_| {
            TargetError::UnsupportedDriver(format!(
                "kernel parameter space {KERNEL_PARAMETER_BYTES}"
            ))
        })?,
        max_argument_bytes: KERNEL_PARAMETER_BYTES,
        max_allocation_bytes: max_allocation_bytes(global_memory_bytes),
        max_allocation_alignment: ALLOCATION_ALIGNMENT,
        max_index_bits: 64,
        subgroup_width: Some(
            u32::try_from(properties.subgroup_width.get()).expect("a wavefront's width fits u32"),
        ),
    };
    let dtypes = DataTypeSupport {
        scalars: [
            DType::F32,
            DType::F16,
            DType::BF16,
            DType::I32,
            DType::U32,
            DType::U64,
            DType::Bool,
        ]
        .into_iter()
        .collect(),
        atomics: [DType::F32, DType::I32, DType::U32].into_iter().collect(),
        representations: registry::representations()
            .iter()
            .filter(|info| info.layout == registry::Layout::Packet)
            .map(|info| info.id)
            .collect(),
    };
    let numerics = NumericalEnvironment {
        contraction_available: true,
        flush_to_zero_available: true,
        approximate_transcendentals: [
            MathOp::Exp,
            MathOp::Log,
            MathOp::Sin,
            MathOp::Cos,
            MathOp::Sqrt,
            MathOp::Rsqrt,
        ]
        .into_iter()
        .map(MathOp::name)
        .collect(),
        denormals_preserved: true,
    };
    let identity = CompatibilityIdentity {
        backend: BackendName::Hip,
        backend_revision: BACKEND_REVISION,
        hardware,
        driver: driver_api.to_string(),
        toolchain: format!("hiprtc {gcn_arch_name}"),
        fingerprint: fingerprint(&specs, &limits, &dtypes, &numerics),
    };
    Ok(DiscoveredTarget {
        identity,
        limits,
        dtypes,
        vectors: VectorSupport::default(),
        numerics,
        device_info: specs,
        kernel_abi: HipKernelAbi,
        local_realization: LocalRealizationPolicy {
            workgroup: LocalRealization::NativeDynamic,
            participant: LocalRealization::InvocationScratchPerParticipant,
            register: LocalRealization::InvocationScratchPerParticipant,
        },
    })
}

#[allow(dead_code)]
pub(crate) fn device_for_opened(
    ordinal: u32,
) -> Result<Arc<seismic_native_target::DeviceDescription<Hip>>, TargetError> {
    let parts = discover(ordinal)?;
    Ok(Arc::new(assemble_device_description(
        parts,
        capability::registry(),
    )?))
}

pub(crate) fn profile_for_opened(
    service: &crate::Device,
    device: Arc<seismic_native_target::DeviceDescription<Hip>>,
    programs: &HipPrograms,
) -> Result<seismic_compiler::evaluation::AnalyticalEvaluationContext<Hip>, TargetError> {
    let total_started = Instant::now();
    let (ordinal, context, stream) = (service.ordinal(), service.context(), service.stream());
    if context.ordinal()
        != c_int::try_from(ordinal).map_err(|_| {
            TargetError::DeviceUnavailable(format!("ordinal {ordinal} exceeds the driver ABI"))
        })?
        || !Arc::ptr_eq(context, stream.context())
    {
        panic!("HIP profile acquisition received a context/stream for another opened device")
    }
    let (services, composition_qualification, probe_build_ns, probe_execution_ns) =
        acquire_services(service, device.device_info(), programs)?;
    let execution_parts = ExecutionProfileParts::new(
        device,
        "seismic-hip-probes-v1-classified-host-confidence95",
        services,
        ProfileAcquisitionMetrics {
            identity_and_limits_ns: 0,
            probe_build_ns,
            probe_execution_ns,
            total_ns: u64::try_from(total_started.elapsed().as_nanos()).unwrap_or(u64::MAX),
        },
        composition_qualification,
    );
    seismic_compiler::evaluation::AnalyticalEvaluationContext::assemble(
        execution_parts,
        crate::model::HipAnalyticalModel,
    )
}

const GPU_PROBE_REPETITIONS: usize = 64;
const HOST_DETERMINISTIC_REPETITIONS: usize = 9;
const HOST_STOCHASTIC_REPETITIONS: usize = 64;
const GPU_CONFIDENCE_Z_95: f64 = 1.96;
const HIP_EVENT_TIMER_RESOLUTION_NS: u64 = 500;
const MAX_GPU_ACQUISITION_ROUNDS: usize = 3;
const MAX_HOST_ACQUISITION_ROUNDS: usize = 8;

fn acquire_services(
    service: &crate::Device,
    specs: &HipDeviceInfo,
    programs: &HipPrograms,
) -> Result<
    (
        Vec<ServiceDefinition>,
        CompositionQualificationParts,
        u64,
        u64,
    ),
    TargetError,
> {
    let (context, stream) = (service.context(), service.stream());
    let build_started = Instant::now();
    let source = seismic_native_target::ProgramSource {
        text: PROBE_SOURCE.to_owned(),
        entries: PROBE_ENTRIES
            .into_iter()
            .map(seismic_native_target::ProgramEntry::named)
            .collect(),
    };
    let formed = programs
        .form(std::slice::from_ref(&source))
        .map_err(|error| TargetError::DeviceUnavailable(format!("HIP probe formation: {error:?}")))?;
    let probe = |entry: &str| {
        let (module, position) = formed[0].program(&seismic_native_target::ProgramEntry::named(entry));
        module.function(position)
    };
    let empty = probe("probe_empty");
    let probe_build_ns = u64::try_from(build_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
    let execution_started = Instant::now();
    let allocation = Allocation::new(context, 4096).map_err(unavailable)?;
    let timer_resolution = event_timer_resolution();
    let baseline = measure_kernel_sequence_difference(
        context,
        stream,
        empty,
        allocation.pointer,
        4_096,
        8_192,
        timer_resolution,
        2,
        "probe_empty",
    )?;
    let mut definitions = Vec::new();
    let mut add_kernel = |class,
                          entry: &'static str,
                          latency_block: [u32; 3],
                          capacity_block: [u32; 3],
                          operations_per_thread: u64,
                          participants_per_unit: u64,
                          topology: ResourceTopology|
     -> Result<(), TargetError> {
        let function = probe(entry);
        let latency_units = u64::from(latency_block[0])
            * u64::from(latency_block[1])
            * u64::from(latency_block[2])
            * operations_per_thread
            / participants_per_unit;
        let capacity_grid = [
            u32::try_from(specs.properties.units.get())
                .expect("a device's CUs/WGPs fit u32")
                .max(1),
            1,
            1,
        ];
        let capacity_units = u64::from(capacity_grid[0])
            * u64::from(capacity_block[0])
            * u64::from(capacity_block[1])
            * u64::from(capacity_block[2])
            * operations_per_thread
            / participants_per_unit;
        let percent = match service_accuracy(class) {
            ServiceAccuracyClass::Compute => 1,
            ServiceAccuracyClass::MemoryOrTransfer => 2,
        };
        let mut accepted = None;
        let mut last = None;
        for _ in 0..MAX_GPU_ACQUISITION_ROUNDS {
            let latency = measure_kernel(
                context,
                stream,
                function,
                allocation.pointer,
                [1, 1, 1],
                latency_block,
                latency_units,
                None,
            )?;
            let saturated = measure_kernel(
                context,
                stream,
                function,
                allocation.pointer,
                capacity_grid,
                capacity_block,
                capacity_units,
                (entry == "probe_repack").then_some(64),
            )?;
            let dependency = widen_interval(
                normalized_confidence_interval(&latency.observations),
                timer_resolution,
            );
            let capacity = widen_interval(
                differential_wave_confidence_interval(
                    &saturated.observations,
                    &baseline.observations,
                    topology,
                ),
                timer_resolution,
            );
            last = Some((dependency, capacity));
            if interval_qualified(dependency, percent) && interval_qualified(capacity, percent) {
                accepted = Some((latency, saturated));
                break;
            }
        }
        let (latency, saturated) = accepted.ok_or_else(|| {
            let unavailable = DurationInterval::new(0, u64::MAX, 1);
            let (dependency, capacity) = last.unwrap_or((unavailable, unavailable));
            TargetError::DeviceUnavailable(format!(
                "HIP service probe `{entry}` failed its {percent}% qualification after {MAX_GPU_ACQUISITION_ROUNDS} rounds (dependency {}/{}, {}/{}, capacity {}/{}, {}/{})",
                dependency.lower_numerator,
                dependency.denominator,
                dependency.upper_numerator,
                dependency.denominator,
                capacity.lower_numerator,
                capacity.denominator,
                capacity.upper_numerator,
                capacity.denominator,
            ))
        })?;
        definitions.push(measured_definition(
            class,
            topology,
            entry,
            timer_resolution,
            &baseline,
            &latency,
            &saturated,
        ));
        Ok(())
    };
    let units = u32::try_from(specs.properties.units.get())
        .expect("a device's CUs fit u32")
        .max(1);
    let lanes = u32::try_from(specs.properties.threads_per_unit.get())
        .expect("a CU's threads fit u32")
        .max(1);
    let compute_topology = ResourceTopology {
        resources: units,
        max_concurrency: lanes,
    };
    add_kernel(
        SERVICE_INSTRUCTION,
        "probe_instruction",
        [1, 1, 1],
        [128, 1, 1],
        1_048_576,
        1,
        compute_topology,
    )?;
    add_kernel(
        SERVICE_GLOBAL_READ,
        "probe_global_read",
        [1, 1, 1],
        [128, 1, 1],
        65_536,
        1,
        compute_topology,
    )?;
    add_kernel(
        SERVICE_GLOBAL_WRITE,
        "probe_global_write",
        [1, 1, 1],
        [128, 1, 1],
        65_536,
        1,
        compute_topology,
    )?;
    add_kernel(
        SERVICE_SHARED_READ,
        "probe_shared_read",
        [1, 1, 1],
        [128, 1, 1],
        262_144,
        1,
        compute_topology,
    )?;
    add_kernel(
        SERVICE_SHARED_WRITE,
        "probe_shared_write",
        [1, 1, 1],
        [128, 1, 1],
        262_144,
        1,
        compute_topology,
    )?;
    add_kernel(
        SERVICE_ATOMIC,
        "probe_atomic",
        [1, 1, 1],
        [128, 1, 1],
        65_536,
        1,
        compute_topology,
    )?;
    add_kernel(
        SERVICE_BARRIER,
        "probe_barrier",
        [32, 1, 1],
        [128, 1, 1],
        65_536,
        1,
        compute_topology,
    )?;
    add_kernel(
        SERVICE_SUBGROUP,
        "probe_subgroup",
        [32, 1, 1],
        [128, 1, 1],
        1_048_576,
        1,
        compute_topology,
    )?;
    add_kernel(
        SERVICE_MATRIX,
        "probe_matrix",
        [32, 1, 1],
        [128, 1, 1],
        65_536,
        32,
        ResourceTopology {
            resources: units,
            max_concurrency: (lanes / 32).max(1),
        },
    )?;
    add_kernel(
        SERVICE_REPACK,
        "probe_repack",
        [1, 1, 1],
        [128, 1, 1],
        262_144,
        1,
        compute_topology,
    )?;

    definitions.extend(acquire_core_services(
        service,
        &allocation,
        timer_resolution,
        &baseline,
    )?);
    let composition_observations = measure_kernel_sequence_difference(
        context,
        stream,
        empty,
        allocation.pointer,
        2_048,
        4_096,
        timer_resolution,
        5,
        "composition_empty",
    )?;
    let observed = widen_interval(
        confidence_interval(&composition_observations.observations),
        timer_resolution,
    );
    let mut qualification_digest = Sha256::new();
    for observation in &composition_observations.observations {
        qualification_digest.update((observation.nanoseconds.ceil() as u64).to_le_bytes());
    }
    let composition_qualification = CompositionQualificationParts {
        suite_revision: "seismic-hip-composition-v1-event-resolution-confidence95",
        cases: vec![CompositionQualificationCase {
            stable_name: "adjacent-2048-empty-launches",
            demands: vec![seismic_estimator::ConcreteExecutionDemand {
                class: SERVICE_SUBMISSION,
                units: 2_048,
                mode: seismic_estimator::DemandMode::DependencyLatency,
            }],
            observed_ns: observed,
        }],
        observations_digest: qualification_digest.finalize().into(),
    };
    let probe_execution_ns =
        u64::try_from(execution_started.elapsed().as_nanos()).unwrap_or(u64::MAX);
    Ok((
        definitions,
        composition_qualification,
        probe_build_ns,
        probe_execution_ns,
    ))
}

const PROBE_ENTRIES: [&str; 11] = [
    "probe_empty",
    "probe_instruction",
    "probe_global_read",
    "probe_global_write",
    "probe_shared_read",
    "probe_shared_write",
    "probe_atomic",
    "probe_barrier",
    "probe_subgroup",
    "probe_matrix",
    "probe_repack",
];

const PROBE_SOURCE: &str = r#"
extern "C" __global__ void probe_empty(unsigned long long output) { (void)output; }

extern "C" __global__ void probe_instruction(unsigned long long output) {
  unsigned int x = threadIdx.x;
  for (unsigned int i = 0; i < 1048576u; ++i) {
    x = x * 1664525u + 1013904223u;
  }
  if (threadIdx.x == 0 && blockIdx.x == 0) *reinterpret_cast<unsigned int*>(output) = x;
}

extern "C" __global__ void probe_global_read(unsigned long long output) {
  volatile unsigned int* p = reinterpret_cast<volatile unsigned int*>(output);
  unsigned int x = 0;
  for (unsigned int i = 0; i < 65536u; ++i) {
    x += *p;
  }
  if (threadIdx.x == 0 && blockIdx.x == 0) *reinterpret_cast<unsigned int*>(output) = x;
}

extern "C" __global__ void probe_global_write(unsigned long long output) {
  volatile unsigned int* p = reinterpret_cast<volatile unsigned int*>(output);
  for (unsigned int i = 0; i < 65536u; ++i) {
    *p = i;
  }
}

extern "C" __global__ void probe_shared_read(unsigned long long output) {
  __shared__ volatile unsigned int s[128];
  if (threadIdx.x < 128) s[threadIdx.x] = 1u;
  __syncthreads();
  unsigned int x = 0;
  unsigned int idx = threadIdx.x & 127u;
  for (unsigned int i = 0; i < 262144u; ++i) {
    x += s[idx];
  }
  if (threadIdx.x == 0 && blockIdx.x == 0) *reinterpret_cast<unsigned int*>(output) = x;
}

extern "C" __global__ void probe_shared_write(unsigned long long output) {
  (void)output;
  __shared__ volatile unsigned int s[128];
  unsigned int idx = threadIdx.x & 127u;
  for (unsigned int i = 0; i < 262144u; ++i) {
    s[idx] = i;
  }
}

extern "C" __global__ void probe_atomic(unsigned long long output) {
  unsigned int* p = reinterpret_cast<unsigned int*>(output);
  for (unsigned int i = 0; i < 65536u; ++i) {
    atomicAdd(p, 1u);
  }
}

extern "C" __global__ void probe_barrier(unsigned long long output) {
  (void)output;
  for (unsigned int i = 0; i < 65536u; ++i) {
    __syncthreads();
  }
}

extern "C" __global__ void probe_subgroup(unsigned long long output) {
  int x = static_cast<int>(threadIdx.x & 31u);
  for (unsigned int i = 0; i < 1048576u; ++i) {
    x = __shfl(x, 0, 32) + 1;
  }
  if (threadIdx.x == 0 && blockIdx.x == 0) *reinterpret_cast<int*>(output) = x;
}

extern "C" __global__ void probe_matrix(unsigned long long output) {
  float acc = 0.0f;
  float a = static_cast<float>(threadIdx.x & 31u) * 0.01f;
  float b = 1.0001f;
  for (unsigned int i = 0; i < 65536u; ++i) {
    acc = __fmaf_rn(a, b, acc);
  }
  if (threadIdx.x == 0 && blockIdx.x == 0) *reinterpret_cast<float*>(output) = acc;
}

extern "C" __global__ void probe_repack(unsigned long long output) {
  unsigned char* p = reinterpret_cast<unsigned char*>(output);
  unsigned int off = (blockIdx.x * 128u + threadIdx.x) & 4095u;
  unsigned int x = p[off];
  for (unsigned int i = 0; i < 262144u; ++i) {
    x = ((x << 4) | (x >> 4)) ^ i;
  }
  p[off] = static_cast<unsigned char>(x);
}
"#;

#[derive(Clone, Copy)]
struct ProbeObservation {
    nanoseconds: f64,
    units: u64,
}

struct AcquiredBatch {
    observations: Vec<ProbeObservation>,
    acquisition_duration_ns: u64,
    timing: BatchTiming,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum BatchTiming {
    Device,
    Host(HostSpread),
}

fn interval_qualified(interval: DurationInterval, percent: u128) -> bool {
    if interval.upper_numerator == 0 {
        return true;
    }
    let width = u128::from(interval.upper_numerator - interval.lower_numerator);
    let midpoint_twice =
        u128::from(interval.upper_numerator) + u128::from(interval.lower_numerator);
    width * 100 <= midpoint_twice * percent
}

fn widen_interval(interval: DurationInterval, timer: DurationInterval) -> DurationInterval {
    let uncertainty = timer.upper_numerator.saturating_mul(2);
    DurationInterval::new(
        interval.lower_numerator.saturating_sub(uncertainty),
        interval.upper_numerator.saturating_add(uncertainty),
        interval.denominator,
    )
}

fn acquisition_failure(
    probe: &str,
    percent: u128,
    interval: DurationInterval,
    rounds: usize,
) -> TargetError {
    TargetError::DeviceUnavailable(format!(
        "HIP service probe `{probe}` interval {}/{}..{}/{} ns exceeded its {percent}% relative half-width qualification after {rounds} fixed acquisition rounds",
        interval.lower_numerator,
        interval.denominator,
        interval.upper_numerator,
        interval.denominator,
    ))
}

fn event_timer_resolution() -> DurationInterval {
    DurationInterval::new(
        HIP_EVENT_TIMER_RESOLUTION_NS,
        HIP_EVENT_TIMER_RESOLUTION_NS,
        1,
    )
}

fn measure_kernel(
    context: &Arc<Context>,
    stream: &Arc<Stream>,
    function: crate::driver::Handle,
    output: u64,
    grid: [u32; 3],
    block: [u32; 3],
    units: u64,
    warmup_override: Option<usize>,
) -> Result<AcquiredBatch, TargetError> {
    let warmups = warmup_override.unwrap_or_else(|| {
        if units < 8_192 {
            1_024
        } else if grid == [1, 1, 1] {
            64
        } else {
            8
        }
    });
    let acquisition_started = Instant::now();
    let _current = context.enter().map_err(unavailable)?;
    let mut output = output;
    let mut params = [(&mut output as *mut u64).cast::<std::ffi::c_void>()];
    for _ in 0..warmups {
        enqueue_kernel(context, stream, function, grid, block, &mut params)?;
    }
    stream.synchronize().map_err(unavailable)?;
    let mut observations = Vec::with_capacity(GPU_PROBE_REPETITIONS);
    let mut events = Vec::with_capacity(GPU_PROBE_REPETITIONS);
    for _ in 0..GPU_PROBE_REPETITIONS {
        let start = Event::new(context).map_err(unavailable)?;
        let end = Event::new(context).map_err(unavailable)?;
        start.record(stream).map_err(unavailable)?;
        enqueue_kernel(context, stream, function, grid, block, &mut params)?;
        end.record(stream).map_err(unavailable)?;
        events.push((start, end));
    }
    stream.synchronize().map_err(unavailable)?;
    for (start, end) in events {
        observations.push(ProbeObservation {
            nanoseconds: Event::elapsed_ns(&start, &end).map_err(unavailable)?,
            units,
        });
    }
    drop(_current);
    Ok(AcquiredBatch {
        observations,
        acquisition_duration_ns: u64::try_from(acquisition_started.elapsed().as_nanos())
            .unwrap_or(u64::MAX),
        timing: BatchTiming::Device,
    })
}

fn enqueue_kernel(
    context: &Arc<Context>,
    stream: &Arc<Stream>,
    function: crate::driver::Handle,
    grid: [u32; 3],
    block: [u32; 3],
    params: &mut [*mut std::ffi::c_void; 1],
) -> Result<(), TargetError> {
    let status = unsafe {
        context.enqueue().launch(
            false,
            function,
            grid,
            block,
            0,
            stream.raw(),
            params.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    context
        .driver
        .check(status, "profile probe launch")
        .map_err(unavailable)?;
    Ok(())
}

fn measure_kernel_sequence_difference(
    context: &Arc<Context>,
    stream: &Arc<Stream>,
    function: crate::driver::Handle,
    output: u64,
    small: u64,
    large: u64,
    timer_resolution: DurationInterval,
    percent: u128,
    probe: &str,
) -> Result<AcquiredBatch, TargetError> {
    let units = large
        .checked_sub(small)
        .filter(|units| *units > 0)
        .ok_or_else(|| {
            TargetError::DeviceUnavailable(
                "HIP adjacent-launch probe requires ordered positive work counts".into(),
            )
        })?;
    let mut last = None;
    for _ in 0..MAX_GPU_ACQUISITION_ROUNDS {
        let batch = measure_kernel_sequence_difference_round(
            context, stream, function, output, small, large, units,
        )?;
        let interval = widen_interval(
            normalized_confidence_interval(&batch.observations),
            timer_resolution,
        );
        if interval_qualified(interval, percent) {
            return Ok(batch);
        }
        last = Some(interval);
    }
    Err(acquisition_failure(
        probe,
        percent,
        last.unwrap_or_else(|| DurationInterval::new(0, u64::MAX, 1)),
        MAX_GPU_ACQUISITION_ROUNDS,
    ))
}

fn measure_kernel_sequence_difference_round(
    context: &Arc<Context>,
    stream: &Arc<Stream>,
    function: crate::driver::Handle,
    output: u64,
    small: u64,
    large: u64,
    units: u64,
) -> Result<AcquiredBatch, TargetError> {
    let acquisition_started = Instant::now();
    let mut output = output;
    let mut params = [(&mut output as *mut u64).cast::<std::ffi::c_void>()];
    let _current = context.enter().map_err(unavailable)?;
    for _ in 0..large {
        enqueue_kernel(context, stream, function, [1, 1, 1], [1, 1, 1], &mut params)?;
    }
    stream.synchronize().map_err(unavailable)?;
    let mut events = Vec::with_capacity(GPU_PROBE_REPETITIONS);
    for _ in 0..GPU_PROBE_REPETITIONS {
        let small_start = Event::new(context).map_err(unavailable)?;
        let small_end = Event::new(context).map_err(unavailable)?;
        let large_start = Event::new(context).map_err(unavailable)?;
        let large_end = Event::new(context).map_err(unavailable)?;
        small_start.record(stream).map_err(unavailable)?;
        for _ in 0..small {
            enqueue_kernel(context, stream, function, [1, 1, 1], [1, 1, 1], &mut params)?;
        }
        small_end.record(stream).map_err(unavailable)?;
        large_start.record(stream).map_err(unavailable)?;
        for _ in 0..large {
            enqueue_kernel(context, stream, function, [1, 1, 1], [1, 1, 1], &mut params)?;
        }
        large_end.record(stream).map_err(unavailable)?;
        events.push((small_start, small_end, large_start, large_end));
    }
    stream.synchronize().map_err(unavailable)?;
    let mut observations = Vec::with_capacity(GPU_PROBE_REPETITIONS);
    for (small_start, small_end, large_start, large_end) in events {
        let small_ns = Event::elapsed_ns(&small_start, &small_end).map_err(unavailable)?;
        let large_ns = Event::elapsed_ns(&large_start, &large_end).map_err(unavailable)?;
        if large_ns <= small_ns {
            return Err(TargetError::DeviceUnavailable(
                "HIP adjacent-launch timestamps were not monotone".into(),
            ));
        }
        observations.push(ProbeObservation {
            nanoseconds: large_ns - small_ns,
            units,
        });
    }
    drop(_current);
    Ok(AcquiredBatch {
        observations,
        acquisition_duration_ns: u64::try_from(acquisition_started.elapsed().as_nanos())
            .unwrap_or(u64::MAX),
        timing: BatchTiming::Device,
    })
}

fn measured_definition(
    class: ServiceClassId,
    topology: ResourceTopology,
    probe: &'static str,
    timer_resolution_ns: DurationInterval,
    baseline: &AcquiredBatch,
    latency: &AcquiredBatch,
    saturated: &AcquiredBatch,
) -> ServiceDefinition {
    let extrema = latency.timing == BatchTiming::Host(HostSpread::Extrema);
    let latency_interval = widen_interval(
        if extrema {
            normalized_observation_interval(&latency.observations)
        } else {
            normalized_confidence_interval(&latency.observations)
        },
        timer_resolution_ns,
    );
    let capacity_interval = if class == SERVICE_SUBMISSION {
        widen_interval(
            normalized_confidence_interval(&saturated.observations),
            timer_resolution_ns,
        )
    } else if extrema {
        widen_interval(
            differential_wave_interval(&saturated.observations, &baseline.observations, topology),
            timer_resolution_ns,
        )
    } else {
        widen_interval(
            differential_wave_confidence_interval(
                &saturated.observations,
                &baseline.observations,
                topology,
            ),
            timer_resolution_ns,
        )
    };
    let method = match latency.timing {
        BatchTiming::Host(HostSpread::Confidence) => {
            "calibrated-whole-batch-v1/host-monotonic-confidence95-differential"
        }
        BatchTiming::Host(HostSpread::Extrema) => {
            "calibrated-whole-batch-v1/host-monotonic-extrema-differential"
        }
        BatchTiming::Device => "bounded-whole-batch-v1/hip-event-500ns-confidence95-differential",
    };
    let saturated_units = saturated
        .observations
        .first()
        .map(|item| item.units)
        .unwrap_or(1)
        .max(1);
    let accuracy = service_accuracy(class);
    ServiceDefinition {
        class,
        correlation: ServiceCorrelationId::new(class.stable_name()),
        qualification: ServiceQualificationDomain {
            minimum_units: 1,
            maximum_units: saturated_units.max(2),
            maximum_concurrent_uses: u64::from(topology.resources)
                .checked_mul(u64::from(topology.max_concurrency))
                .expect("validated HIP service topology exceeds u64"),
        },
        accuracy,
        topology,
        dependency_latency: latency_interval,
        saturated_capacity: ServiceCurve {
            setup: DurationInterval::new(0, 0, 1),
            regimes: vec![ServiceCurveRegime {
                max_units: None,
                per_unit: capacity_interval,
            }],
        },
        provenance: FactProvenance::Measured {
            batches: vec![
                measurement_batch(
                    probe,
                    method,
                    baseline
                        .observations
                        .first()
                        .map(|item| item.units)
                        .unwrap_or(1)
                        .max(1),
                    timer_resolution_ns,
                    &baseline.observations,
                    baseline.acquisition_duration_ns,
                ),
                measurement_batch(
                    probe,
                    method,
                    latency
                        .observations
                        .first()
                        .map(|item| item.units)
                        .unwrap_or(1)
                        .max(1),
                    timer_resolution_ns,
                    &latency.observations,
                    latency.acquisition_duration_ns,
                ),
                measurement_batch(
                    probe,
                    method,
                    saturated_units,
                    timer_resolution_ns,
                    &saturated.observations,
                    saturated.acquisition_duration_ns,
                ),
            ]
            .into_boxed_slice(),
        },
    }
}

fn service_accuracy(class: ServiceClassId) -> ServiceAccuracyClass {
    if matches!(
        class,
        SERVICE_GLOBAL_READ
            | SERVICE_GLOBAL_WRITE
            | SERVICE_SHARED_READ
            | SERVICE_SHARED_WRITE
            | SERVICE_ATOMIC
            | SERVICE_REPACK
            | SERVICE_COPY
            | SERVICE_FILL
            | SERVICE_SCALAR_READ
            | SERVICE_SUBMISSION
            | SERVICE_ALLOCATION_INSTANCE
            | SERVICE_TENSOR_PUBLICATION
    ) {
        ServiceAccuracyClass::MemoryOrTransfer
    } else {
        ServiceAccuracyClass::Compute
    }
}

fn measurement_batch(
    probe: &'static str,
    method: &'static str,
    workload_units: u64,
    timer_resolution_ns: DurationInterval,
    observations: &[ProbeObservation],
    acquisition_duration_ns: u64,
) -> MeasurementBatch {
    let observations_ns = observations
        .iter()
        .map(|item| item.nanoseconds.ceil() as u64)
        .collect::<Vec<_>>();
    let mut digest = Sha256::new();
    for observation in &observations_ns {
        digest.update(observation.to_le_bytes());
    }
    MeasurementBatch {
        probe,
        method,
        timer_resolution_ns,
        series: MeasurementSeries::single(workload_units, observations_ns),
        observations_digest: digest.finalize().into(),
        acquisition_duration_ns,
    }
}

fn observation_interval(observations: &[ProbeObservation]) -> DurationInterval {
    let lower = observations
        .iter()
        .map(|observation| observation.nanoseconds)
        .min_by(f64::total_cmp)
        .unwrap_or(0.0);
    let upper = observations
        .iter()
        .map(|observation| observation.nanoseconds)
        .max_by(f64::total_cmp)
        .unwrap_or(0.0);
    DurationInterval::new(
        lower.floor().max(0.0) as u64,
        upper.ceil().max(0.0) as u64,
        1,
    )
}

fn mean_and_standard_error(values: &[f64]) -> (f64, f64) {
    if values.is_empty() {
        return (0.0, 0.0);
    }
    let mean = values.iter().sum::<f64>() / values.len() as f64;
    if values.len() == 1 {
        return (mean, 0.0);
    }
    let variance = values
        .iter()
        .map(|value| {
            let residual = value - mean;
            residual * residual
        })
        .sum::<f64>()
        / (values.len() - 1) as f64;
    (mean, (variance / values.len() as f64).sqrt())
}

fn confidence_interval(observations: &[ProbeObservation]) -> DurationInterval {
    let values = observations
        .iter()
        .map(|observation| observation.nanoseconds)
        .collect::<Vec<_>>();
    let (mean, standard_error) = mean_and_standard_error(&values);
    let radius = GPU_CONFIDENCE_Z_95 * standard_error;
    DurationInterval::new(
        (mean - radius).max(0.0).floor() as u64,
        (mean + radius).max(0.0).ceil() as u64,
        1,
    )
}

fn normalized_confidence_interval(observations: &[ProbeObservation]) -> DurationInterval {
    let units = observations
        .first()
        .map(|observation| observation.units)
        .unwrap_or(1)
        .max(1);
    let total = confidence_interval(observations);
    DurationInterval::new(total.lower_numerator, total.upper_numerator, units)
}

fn normalized_observation_interval(observations: &[ProbeObservation]) -> DurationInterval {
    let units = observations
        .first()
        .map(|observation| observation.units)
        .unwrap_or(1)
        .max(1);
    let total = observation_interval(observations);
    DurationInterval::new(total.lower_numerator, total.upper_numerator, units)
}

fn differential_interval(
    observations: &[ProbeObservation],
    baseline: &[ProbeObservation],
) -> DurationInterval {
    let units = observations
        .first()
        .map(|observation| observation.units)
        .unwrap_or(1)
        .max(1);
    let baseline_units = baseline
        .first()
        .map(|observation| observation.units)
        .unwrap_or(1)
        .max(1);
    let baseline_min = baseline
        .iter()
        .map(|observation| observation.nanoseconds / baseline_units as f64)
        .min_by(f64::total_cmp)
        .unwrap_or(0.0);
    let baseline_max = baseline
        .iter()
        .map(|observation| observation.nanoseconds / baseline_units as f64)
        .max_by(f64::total_cmp)
        .unwrap_or(0.0);
    let lower = observations
        .iter()
        .map(|observation| (observation.nanoseconds - baseline_max).max(0.0))
        .min_by(f64::total_cmp)
        .unwrap_or(0.0);
    let upper = observations
        .iter()
        .map(|observation| (observation.nanoseconds - baseline_min).max(0.0))
        .max_by(f64::total_cmp)
        .unwrap_or(0.0);
    DurationInterval::new(lower.floor() as u64, upper.ceil() as u64, units)
}

fn differential_wave_interval(
    observations: &[ProbeObservation],
    baseline: &[ProbeObservation],
    topology: ResourceTopology,
) -> DurationInterval {
    let units = observations
        .first()
        .map(|observation| observation.units)
        .unwrap_or(1)
        .max(1);
    let concurrency = u64::from(topology.resources)
        .checked_mul(u64::from(topology.max_concurrency))
        .expect("validated HIP service topology exceeds u64");
    let waves = units.div_ceil(concurrency.max(1)).max(1);
    let residual = differential_interval(observations, baseline);
    DurationInterval::new(residual.lower_numerator, residual.upper_numerator, waves)
}

fn differential_wave_confidence_interval(
    observations: &[ProbeObservation],
    baseline: &[ProbeObservation],
    topology: ResourceTopology,
) -> DurationInterval {
    let units = observations
        .first()
        .map(|observation| observation.units)
        .unwrap_or(1)
        .max(1);
    let baseline_units = baseline
        .first()
        .map(|observation| observation.units)
        .unwrap_or(1)
        .max(1);
    let observed_values = observations
        .iter()
        .map(|observation| observation.nanoseconds)
        .collect::<Vec<_>>();
    let baseline_values = baseline
        .iter()
        .map(|observation| observation.nanoseconds / baseline_units as f64)
        .collect::<Vec<_>>();
    let (observed_mean, observed_error) = mean_and_standard_error(&observed_values);
    let (baseline_mean, baseline_error) = mean_and_standard_error(&baseline_values);
    let mean = (observed_mean - baseline_mean).max(0.0);
    let radius = GPU_CONFIDENCE_Z_95
        * (observed_error * observed_error + baseline_error * baseline_error).sqrt();
    let concurrency = u64::from(topology.resources)
        .checked_mul(u64::from(topology.max_concurrency))
        .expect("validated HIP service topology exceeds u64");
    let waves = units.div_ceil(concurrency.max(1)).max(1);
    DurationInterval::new(
        (mean - radius).max(0.0).floor() as u64,
        (mean + radius).max(0.0).ceil() as u64,
        waves,
    )
}

fn acquire_core_services(
    service: &crate::Device,
    allocation: &Allocation,
    event_resolution: DurationInterval,
    launch_baseline: &AcquiredBatch,
) -> Result<Vec<ServiceDefinition>, TargetError> {
    let (context, stream) = (service.context(), service.stream());
    let topology = ResourceTopology {
        resources: 1,
        max_concurrency: 1,
    };
    let bytes = 64 * 1024 * 1024;
    let transfer_source = Allocation::new(context, bytes).map_err(unavailable)?;
    let transfer_destination = Allocation::new(context, bytes).map_err(unavailable)?;
    let host_resolution = host_timer_resolution()?;
    let host_baseline = measure_host(
        host_resolution,
        1,
        HostSpread::Extrema,
        "probe_host_baseline",
        || {
            std::hint::black_box(());
            Ok(())
        },
    )?;
    let host = |class, probe, observations: AcquiredBatch| {
        measured_definition(
            class,
            topology,
            probe,
            host_resolution,
            &host_baseline,
            &observations,
            &observations,
        )
    };
    <CoreService as AnalyticalService>::ALL
        .iter()
        .map(|core| -> Result<ServiceDefinition, TargetError> {
            let class = core.class();
            Ok(match core {
                CoreService::Submission => measured_definition(
                    class,
                    topology,
                    "probe_empty",
                    event_resolution,
                    launch_baseline,
                    launch_baseline,
                    launch_baseline,
                ),
                CoreService::Copy => {
                    let copy = measure_stream_operation(
                        context,
                        stream,
                        bytes as u64,
                        event_resolution,
                        2,
                        "probe_device_copy",
                        || unsafe {
                            context.driver.check(
                                context.enqueue().memcpy_device_async(
                                    transfer_destination.pointer,
                                    transfer_source.pointer,
                                    bytes,
                                    stream.raw(),
                                ),
                                "profile device copy",
                            )
                        },
                    )?;
                    measured_definition(
                        class,
                        topology,
                        "probe_device_copy",
                        event_resolution,
                        launch_baseline,
                        &copy,
                        &copy,
                    )
                }
                CoreService::Fill => {
                    let fill = measure_stream_operation(
                        context,
                        stream,
                        bytes as u64,
                        event_resolution,
                        2,
                        "probe_device_fill",
                        || unsafe {
                            context.driver.check(
                                context.enqueue().memset_d8_async(
                                    transfer_source.pointer,
                                    0,
                                    bytes,
                                    stream.raw(),
                                ),
                                "profile device fill",
                            )
                        },
                    )?;
                    measured_definition(
                        class,
                        topology,
                        "probe_device_fill",
                        event_resolution,
                        launch_baseline,
                        &fill,
                        &fill,
                    )
                }
                CoreService::ScalarRead => host(
                    class,
                    "probe_scalar_read",
                    measure_host(
                        host_resolution,
                        2,
                        HostSpread::Confidence,
                        "probe_scalar_read",
                        || {
                            let mut bytes = [0u8; 4];
                            allocation.download_at(0, &mut bytes).map_err(unavailable)
                        },
                    )?,
                ),
                CoreService::ScalarMove => host(
                    class,
                    "probe_scalar_move",
                    measure_host(
                        host_resolution,
                        1,
                        HostSpread::Extrema,
                        "probe_scalar_move",
                        || {
                            let source = std::hint::black_box(0x1234_5678_u64);
                            std::hint::black_box(source);
                            Ok(())
                        },
                    )?,
                ),
                CoreService::AllocationInstance => {
                    let entry = service.stores().device.own();
                    host(
                        class,
                        "probe_allocation_instance",
                        measure_host(
                            host_resolution,
                            2,
                            HostSpread::Confidence,
                            "probe_allocation_instance",
                            || {
                                let instance =
                                    <crate::Device as seismic_compiler::executable::DeviceService<
                                        Hip,
                                    >>::allocate(
                                        service,
                                        crate::topology::DEVICE_KIND,
                                        seismic_estimator::ALLOCATION_INSTANCE_BYTES,
                                        256,
                                        &entry,
                                    )
                                    .map_err(|error| {
                                        TargetError::DeviceUnavailable(error.to_string())
                                    })?;
                                drop(std::hint::black_box(instance));
                                Ok(())
                            },
                        )?,
                    )
                }
                CoreService::TensorPublication => {
                    let mut probe = seismic_compiler::executable::TensorPublicationProbe::new();
                    host(
                        class,
                        "probe_tensor_publication",
                        measure_host(
                            host_resolution,
                            2,
                            HostSpread::Confidence,
                            "probe_tensor_publication",
                            || {
                                probe.publish();
                                Ok(())
                            },
                        )?,
                    )
                }
                CoreService::DataCheck => host(
                    class,
                    "probe_data_check",
                    measure_host(
                        host_resolution,
                        1,
                        HostSpread::Extrema,
                        "probe_data_check",
                        || {
                            let left = std::hint::black_box(0x1234_5678_u64);
                            let right = std::hint::black_box(0x1234_5678_u64);
                            std::hint::black_box(left == right);
                            Ok(())
                        },
                    )?,
                ),
            })
        })
        .collect()
}

fn measure_stream_operation(
    context: &Arc<Context>,
    stream: &Arc<Stream>,
    units: u64,
    timer_resolution: DurationInterval,
    percent: u128,
    probe: &str,
    enqueue: impl Fn() -> Result<(), DriverError>,
) -> Result<AcquiredBatch, TargetError> {
    let mut last = None;
    for _ in 0..MAX_GPU_ACQUISITION_ROUNDS {
        let acquisition_started = Instant::now();
        for _ in 0..GPU_PROBE_REPETITIONS {
            enqueue().map_err(unavailable)?;
        }
        stream.synchronize().map_err(unavailable)?;
        let mut events = Vec::with_capacity(GPU_PROBE_REPETITIONS);
        for _ in 0..GPU_PROBE_REPETITIONS {
            let start = Event::new(context).map_err(unavailable)?;
            let end = Event::new(context).map_err(unavailable)?;
            start.record(stream).map_err(unavailable)?;
            enqueue().map_err(unavailable)?;
            end.record(stream).map_err(unavailable)?;
            events.push((start, end));
        }
        stream.synchronize().map_err(unavailable)?;
        let mut observations = Vec::with_capacity(GPU_PROBE_REPETITIONS);
        for (start, end) in events {
            observations.push(ProbeObservation {
                nanoseconds: Event::elapsed_ns(&start, &end).map_err(unavailable)?,
                units,
            });
        }
        let interval = widen_interval(
            normalized_confidence_interval(&observations),
            timer_resolution,
        );
        if interval_qualified(interval, percent) {
            return Ok(AcquiredBatch {
                observations,
                acquisition_duration_ns: u64::try_from(acquisition_started.elapsed().as_nanos())
                    .unwrap_or(u64::MAX),
                timing: BatchTiming::Device,
            });
        }
        last = Some(interval);
    }
    Err(acquisition_failure(
        probe,
        percent,
        last.unwrap_or_else(|| DurationInterval::new(0, u64::MAX, 1)),
        MAX_GPU_ACQUISITION_ROUNDS,
    ))
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum HostSpread {
    Extrema,
    Confidence,
}

impl HostSpread {
    fn repetitions(self) -> usize {
        match self {
            Self::Extrema => HOST_DETERMINISTIC_REPETITIONS,
            Self::Confidence => HOST_STOCHASTIC_REPETITIONS,
        }
    }

    fn interval(self, observations: &[ProbeObservation]) -> DurationInterval {
        match self {
            Self::Extrema => normalized_observation_interval(observations),
            Self::Confidence => normalized_confidence_interval(observations),
        }
    }
}

fn measure_host(
    timer_resolution: DurationInterval,
    percent: u64,
    spread: HostSpread,
    probe: &str,
    mut operation: impl FnMut() -> Result<(), TargetError>,
) -> Result<AcquiredBatch, TargetError> {
    let mut observe = |units: u64| -> Result<u64, TargetError> {
        let start = Instant::now();
        for _ in 0..units {
            operation()?;
        }
        Ok(u64::try_from(start.elapsed().as_nanos()).unwrap_or(u64::MAX))
    };
    let mut units = seismic_estimator::calibrate_observation_units(
        seismic_estimator::required_observation_ns(timer_resolution.upper_numerator, percent),
        &mut observe,
    )?;
    let mut last = None;
    let mut rounds = 0;
    while rounds < MAX_HOST_ACQUISITION_ROUNDS {
        rounds += 1;
        let acquisition_started = Instant::now();
        observe(units)?;
        let mut observations = Vec::with_capacity(spread.repetitions());
        for _ in 0..spread.repetitions() {
            observations.push(ProbeObservation {
                nanoseconds: observe(units)? as f64,
                units,
            });
        }
        let interval = widen_interval(spread.interval(&observations), timer_resolution);
        if interval_qualified(interval, u128::from(percent)) {
            return Ok(AcquiredBatch {
                observations,
                acquisition_duration_ns: u64::try_from(acquisition_started.elapsed().as_nanos())
                    .unwrap_or(u64::MAX),
                timing: BatchTiming::Host(spread),
            });
        }
        last = Some(interval);
        match seismic_estimator::escalate_observation_units(
            units,
            acquisition_started.elapsed(),
            Some(interval),
            percent,
        ) {
            Some(next) => units = next,
            None => break,
        }
    }
    Err(acquisition_failure(
        probe,
        u128::from(percent),
        last.unwrap_or_else(|| DurationInterval::new(0, u64::MAX, 1)),
        rounds,
    ))
}

fn host_timer_resolution() -> Result<DurationInterval, TargetError> {
    let mut smallest = None;
    for _ in 0..256 {
        let start = Instant::now();
        let elapsed = start.elapsed().as_nanos() as u64;
        if elapsed > 0 {
            smallest = Some(smallest.map_or(elapsed, |current: u64| current.min(elapsed)));
        }
    }
    let resolution = smallest.ok_or_else(|| {
        TargetError::DeviceUnavailable(
            "host monotonic timer did not resolve the fixed HIP host-service probes".into(),
        )
    })?;
    Ok(DurationInterval::new(resolution, resolution, 1))
}

fn fingerprint(
    specs: &HipDeviceInfo,
    limits: &TargetLimits,
    dtypes: &DataTypeSupport,
    numerics: &NumericalEnvironment,
) -> [u8; 32] {
    let mut digest = Sha256::new();
    put_str(&mut digest, registry::REGISTRY_REVISION);
    put_str(&mut digest, BACKEND_REVISION);
    digest.update(specs.device_ordinal.to_le_bytes());
    put_str(&mut digest, &specs.gcn_arch_name);
    digest.update(specs.compute_capability.major.to_le_bytes());
    digest.update(specs.compute_capability.minor.to_le_bytes());
    digest.update(specs.driver_api.0.to_le_bytes());
    digest.update(specs.properties.identity().as_bytes());
    digest.update(specs.codegen_registers_per_thread.to_le_bytes());
    for value in [
        specs.global_memory_bytes,
        specs.max_allocation_bytes,
        specs.kernel_parameter_bytes,
    ] {
        digest.update(value.to_le_bytes());
    }
    for value in limits.max_workgroup_size {
        digest.update(value.to_le_bytes());
    }
    digest.update(limits.max_workgroup_threads.to_le_bytes());
    for value in limits.max_grid {
        digest.update(value.to_le_bytes());
    }
    digest.update(limits.max_workgroup_bytes.to_le_bytes());
    put_option_u64(&mut digest, limits.participant_local_bytes);
    digest.update(limits.max_bindings.to_le_bytes());
    digest.update(limits.max_argument_bytes.to_le_bytes());
    digest.update(limits.max_allocation_bytes.to_le_bytes());
    digest.update(limits.max_allocation_alignment.to_le_bytes());
    digest.update(limits.max_index_bits.to_le_bytes());
    put_option_u32(&mut digest, limits.subgroup_width);
    for dtype in &dtypes.scalars {
        put_str(&mut digest, dtype.name());
    }
    digest.update([0xff]);
    for dtype in &dtypes.atomics {
        put_str(&mut digest, dtype.name());
    }
    digest.update([0xff]);
    for rep in &dtypes.representations {
        digest.update(rep.index().to_le_bytes());
    }
    digest.update([
        u8::from(numerics.contraction_available),
        u8::from(numerics.flush_to_zero_available),
        u8::from(numerics.denormals_preserved),
    ]);
    for op in &numerics.approximate_transcendentals {
        put_str(&mut digest, op);
    }
    digest.finalize().into()
}

fn put_str(digest: &mut Sha256, value: &str) {
    digest.update((value.len() as u64).to_le_bytes());
    digest.update(value.as_bytes());
}

fn put_option_u64(digest: &mut Sha256, value: Option<u64>) {
    match value {
        Some(v) => {
            digest.update([1]);
            digest.update(v.to_le_bytes());
        }
        None => digest.update([0]),
    }
}

fn put_option_u32(digest: &mut Sha256, value: Option<u32>) {
    match value {
        Some(v) => {
            digest.update([1]);
            digest.update(v.to_le_bytes());
        }
        None => digest.update([0]),
    }
}
