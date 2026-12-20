//! HIP (ROCm) backend: target discovery, the sealed capability registry, direct
//! typed-kernel HIP C++ compilation through HIPRTC, and the HIP device
//! service/executor. Mirrors `seismic-cuda` over the AMD HIP runtime; the first
//! admitted target is RDNA4 `gfx1201` (wave32).

mod blocks;
mod buffer;
pub mod capability;
mod command;
mod compile;
pub mod direct;
mod driver;
mod enqueue;
mod executor;
mod graph_cost;
pub mod hiprtc;
pub mod model;
mod open;
pub mod peer;
mod profile;
mod registered;
mod registry;
mod render;
mod rocm_smi;
pub mod toolchain;
pub mod topology;
pub mod transfer;
pub use driver::Event;
pub use executor::{HostGatedDrainGuard, PooledEvent};

/// What `process` holds on the AMD GPU `uuid` as the kernel driver's DRM
/// `fdinfo` counts it; unobserved where Linux cannot say, and on Windows.
pub fn process_footprint(
    process: seismic_native_target::process::ProcessId,
    uuid: [u8; 16],
) -> seismic_native_target::process::ProcessFootprint {
    #[cfg(not(target_os = "windows"))]
    {
        rocm_smi::process_footprint(process, uuid)
    }
    #[cfg(target_os = "windows")]
    {
        let _ = (process, uuid);
        seismic_native_target::process::ProcessFootprint::Unobserved
    }
}

/// UUIDs of HIP devices whose memory is host RAM (APUs such as Strix Halo),
/// enumerated once.
pub fn unified_device_uuids() -> &'static [[u8; 16]] {
    static UNIFIED: std::sync::OnceLock<Vec<[u8; 16]>> = std::sync::OnceLock::new();
    UNIFIED.get_or_init(|| {
        let Ok(count) = device_count() else {
            return Vec::new();
        };
        (0..count)
            .filter_map(|ordinal| describe(ordinal).ok())
            .filter(|descriptor| descriptor.memory_is_host())
            .map(|descriptor| descriptor.uuid)
            .collect()
    })
}

/// The ledger a test's device and allocations charge: one unbounded tally of
/// host RAM.
#[cfg(test)]
fn test_tally() -> seismic_memory::entry::Tally {
    static TALLY: std::sync::OnceLock<seismic_memory::entry::Tally> = std::sync::OnceLock::new();
    TALLY
        .get_or_init(|| {
            seismic_memory::entry::Tally::unbounded(seismic_topology::StoreIdentity::HostRam)
        })
        .clone()
}

/// The stores a test opens a device with ([`test_tally`]).
#[cfg(test)]
pub(crate) fn test_stores() -> HipStores {
    let tally: std::sync::Arc<dyn seismic_memory::entry::Store> = std::sync::Arc::new(test_tally());
    HipStores {
        device: tally.clone(),
        host: tally,
    }
}

/// The entry a test's allocations charge ([`test_tally`]).
#[cfg(test)]
#[allow(dead_code)]
pub(crate) fn test_entry() -> std::sync::Arc<dyn seismic_memory::entry::Entry> {
    std::sync::Arc::new(test_tally())
}

/// Test-only: the first device, opened and held alone for the test; `None`
/// only where the host has no HIP runtime or device, which is refused where
/// `SEISMIC_TEST_BACKEND` selects HIP.
#[cfg(test)]
pub(crate) fn test_device() -> Option<(std::sync::MutexGuard<'static, ()>, OpenedHip)> {
    static DEVICE: std::sync::Mutex<()> = std::sync::Mutex::new(());
    seismic_lang::registry::test_device_reached("opens the HIP test device");
    let exclusive = DEVICE
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let selected = seismic_lang::registry::requested_test_backend() == Some(BackendName::Hip);
    match device_count() {
        Ok(count) if count > 0 => {}
        absent => {
            assert!(!selected, "no selected HIP device: {absent:?}");
            eprintln!("no HIP device: {absent:?}");
            return None;
        }
    }
    let opened = open(0, test_stores())
        .unwrap_or_else(|error| panic!("the HIP device fails to open: {error}"));
    Some((exclusive, opened))
}

/// Test-only: HIP programs of `opened` that compile every source they are
/// given and keep nothing.
#[cfg(test)]
pub(crate) fn test_programs(opened: &OpenedHip) -> HipPrograms {
    use seismic_native_target::{ArtifactKey, Compile, Formed, ProgramSource, Programs, Toolchain};
    struct Compiling(toolchain::HipToolchain);
    impl Programs<toolchain::HipToolchain> for Compiling {
        fn form(
            &self,
            sources: &[ProgramSource],
        ) -> Result<Vec<Formed<direct::DirectModule>>, NativeCompilationError> {
            sources
                .iter()
                .map(|source| {
                    let (_, program) = self.0.compile(source)?;
                    let compile =
                        std::sync::Arc::new(Compile::new(source.entries.clone(), program));
                    Ok(Formed::new(
                        ArtifactKey::of(&[source.text.as_bytes()]),
                        vec![compile],
                    ))
                })
                .collect()
        }
    }
    let gcn_arch = opened.info.gcn_arch_name.clone();
    std::sync::Arc::new(Compiling(toolchain::HipToolchain::new(
        opened.service.clone(),
        gcn_arch,
    )))
}

pub use buffer::Buffer;
pub use capability::HipIntrinsic;
pub use command::{CompiledKernel, OccupancyRelation};
pub use compile::NativeCandidate;
pub use direct::{DagToken, DirectExternalOp};
pub use executor::{
    wddm_non_local_headroom, wddm_non_local_room, Device, Executor, HipStores, MemoryInfo,
    NativeStream,
};
pub use graph_cost::{graph_cost, UNMEASURED as UNMEASURED_GRAPH_COST};
pub use open::{open, open_analytical, usable_memory_bytes, OpenedHip};
pub use peer::BatchOpKind;
pub use profile::{
    describe, device_count, max_allocation_bytes, ComputeCapability, DeviceDescriptor,
    DriverApiVersion, HipDeviceInfo, HipKernelAbi, BACKEND_REVISION,
};
pub use registry::registry;

/// The HIP programs of one opened device ([`toolchain::HipToolchain`]): the
/// one way this backend forms Seismic-IR kernels and its device probe kernels.
pub type HipPrograms =
    std::sync::Arc<dyn seismic_native_target::Programs<toolchain::HipToolchain>>;

use seismic_estimator::ServiceClassId;
use seismic_ir::physical_target::{AddressableResourceClass, IntrinsicIdentityBuilder};
use seismic_lang::registry::BackendName;
use seismic_native_target::{
    DeviceDescription, NativeArtifactMetrics, NativeClusterDomain, NativeCompilationError,
    NativeKernelDescription, NativeKernelIdentity, NativeKernelReflection, NativeLaunchDomain,
    NativeNumericalModeIdentity, NativeResourceUsage, NativeResources,
};
use sha2::{Digest, Sha256};
use std::time::Instant;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Hip;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum HipLaunchMode {
    Independent,
    CooperativeGrid,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct HipNumericalMode;

pub(crate) const SERVICE_INSTRUCTION: ServiceClassId = ServiceClassId::new("hip.scalar-instruction");
pub(crate) const SERVICE_GLOBAL_READ: ServiceClassId = ServiceClassId::new("hip.global-read");
pub(crate) const SERVICE_GLOBAL_WRITE: ServiceClassId = ServiceClassId::new("hip.global-write");
pub(crate) const SERVICE_SHARED_READ: ServiceClassId = ServiceClassId::new("hip.shared-read");
pub(crate) const SERVICE_SHARED_WRITE: ServiceClassId = ServiceClassId::new("hip.shared-write");
pub(crate) const SERVICE_ATOMIC: ServiceClassId = ServiceClassId::new("hip.atomic");
pub(crate) const SERVICE_BARRIER: ServiceClassId = ServiceClassId::new("hip.barrier");
pub(crate) const SERVICE_SUBGROUP: ServiceClassId = ServiceClassId::new("hip.subgroup");
pub(crate) const SERVICE_MATRIX: ServiceClassId = ServiceClassId::new("hip.matrix-wmma");
pub(crate) const SERVICE_REPACK: ServiceClassId = ServiceClassId::new("hip.representation-repack");

/// `hipFuncGetAttribute` keys (`hipFunction_attribute`, ROCm 10.2).
mod function_attribute {
    pub const MAX_THREADS_PER_BLOCK: i32 = 0;
    pub const SHARED_SIZE_BYTES: i32 = 1;
    pub const LOCAL_SIZE_BYTES: i32 = 3;
    pub const NUM_REGS: i32 = 4;
    pub const MAX_DYNAMIC_SHARED_SIZE_BYTES: i32 = 8;
}

fn occupancy_relation(
    context: &std::sync::Arc<crate::driver::Context>,
    function: crate::driver::Handle,
    max_threads: u32,
    max_dynamic_shared: u64,
) -> Result<crate::command::OccupancyRelation, NativeCompilationError> {
    let query = |threads, bytes| {
        crate::driver::occupancy_max_active_blocks(context, function, threads, bytes)
            .map_err(|error| NativeCompilationError::ToolchainFailure(error.to_string()))
    };
    let mut blocks = Vec::with_capacity(max_threads as usize);
    for threads in 1..=max_threads {
        let mut regimes = Vec::new();
        let mut first = 0u64;
        let mut active = query(threads, first)?;
        loop {
            if first == max_dynamic_shared {
                regimes.push((max_dynamic_shared, active));
                break;
            }
            let final_active = query(threads, max_dynamic_shared)?;
            if final_active == active {
                regimes.push((max_dynamic_shared, active));
                break;
            }
            let mut low = first + 1;
            let mut high = max_dynamic_shared;
            while low < high {
                let middle = low + (high - low) / 2;
                if query(threads, middle)? < active {
                    high = middle;
                } else {
                    low = middle + 1;
                }
            }
            regimes.push((low - 1, active));
            first = low;
            active = query(threads, first)?;
        }
        blocks.push(crate::command::BlockOccupancy { threads, regimes });
    }
    Ok(crate::command::OccupancyRelation { blocks })
}

fn active_blocks_expression(
    arena: &mut seismic_lang::expr::ExprArena,
    relation: &crate::command::OccupancyRelation,
    threads: seismic_lang::expr::NatExpr,
    dynamic_shared: seismic_lang::expr::NatExpr,
) -> seismic_lang::expr::NatExpr {
    let mut selected = arena.nat(0);
    for block in &relation.blocks {
        let mut active = arena.nat(0);
        for &(maximum, blocks) in block.regimes.iter().rev() {
            let maximum = arena.nat(maximum);
            let within = arena.nat_cmp(seismic_lang::expr::CmpOp::Le, dynamic_shared, maximum);
            let blocks = arena.nat(u64::from(blocks));
            active = arena.nat_select(within, blocks, active);
        }
        let block_threads = arena.nat(u64::from(block.threads));
        let matches = arena.nat_cmp(seismic_lang::expr::CmpOp::Eq, threads, block_threads);
        selected = arena.nat_select(matches, active, selected);
    }
    selected
}

impl seismic_ir::physical_target::PhysicalDialect for Hip {
    type LaunchDescriptor = HipLaunchMode;
    fn launch_for_participation(
        specs: &HipDeviceInfo,
        requirement: seismic_ir::schedule::LaunchParticipation,
    ) -> Option<HipLaunchMode> {
        match requirement {
            seismic_ir::schedule::LaunchParticipation::Independent => {
                Some(HipLaunchMode::Independent)
            }
            seismic_ir::schedule::LaunchParticipation::CooperativeGrid => specs
                .properties
                .cooperative_launch
                .holds()
                .then_some(HipLaunchMode::CooperativeGrid),
        }
    }

    fn ordinary_launch() -> Self::LaunchDescriptor {
        HipLaunchMode::Independent
    }

    const NAME: BackendName = BackendName::Hip;
    type Intrinsic = HipIntrinsic;
    type DeviceInfo = HipDeviceInfo;

    fn write_intrinsic_identity(intrinsic: &HipIntrinsic, identity: &mut IntrinsicIdentityBuilder) {
        match intrinsic {
            HipIntrinsic::LaneIndex => identity.variant("lane-index"),
            HipIntrinsic::Shuffle { dtype } => {
                identity.variant("shuffle");
                identity.dtype(*dtype);
            }
            HipIntrinsic::SubgroupReduce { op, dtype } => {
                identity.variant("subgroup-reduce");
                identity.u32(match op {
                    seismic_lang::intrinsics::ReduceOp::Sum => 0,
                    seismic_lang::intrinsics::ReduceOp::Max => 1,
                    seismic_lang::intrinsics::ReduceOp::Min => 2,
                    seismic_lang::intrinsics::ReduceOp::Argmax => 3,
                });
                identity.dtype(*dtype);
            }
            HipIntrinsic::MatrixMatmul {
                elem,
                a,
                b,
                destination,
            } => {
                identity.variant("matrix-matmul");
                identity.dtype(*elem);
                identity.logical_tensor(a);
                identity.logical_tensor(b);
                identity.logical_tensor(destination);
            }
            HipIntrinsic::MatrixMatmulAdd {
                elem,
                a,
                b,
                c,
                destination,
            } => {
                identity.variant("matrix-matmul-add");
                identity.dtype(*elem);
                identity.logical_tensor(a);
                identity.logical_tensor(b);
                identity.logical_tensor(c);
                identity.logical_tensor(destination);
            }
        }
    }

    fn intrinsic_numerics(
        _specs: &Self::DeviceInfo,
        signature: &seismic_lang::registry::IntrinsicSignature,
        _intrinsic: &Self::Intrinsic,
    ) -> seismic_ir::physical_target::IntrinsicNumericalSemantics {
        seismic_ir::physical_target::IntrinsicNumericalSemantics {
            arithmetic: signature.numerical.clone(),
            // HIPRTC compiles with `-ffp-contract=off` and without
            // `-fgpu-flush-denormals-to-zero`; no implicit flush relaxation.
            flush_to_zero: false,
        }
    }

    fn intrinsic_addressable_resources(
        _intrinsic: &Self::Intrinsic,
    ) -> Vec<seismic_ir::kernel::ops::AddressableResourceHandle> {
        Vec::new()
    }
}

impl seismic_native_target::TargetFamily for Hip {
    type KernelAbi = HipKernelAbi;
    type NativeNumericalMode = HipNumericalMode;
    type NativeProperties = OccupancyRelation;
}

pub struct HipNativeCompiler;
static HIP_NATIVE_COMPILER: HipNativeCompiler = HipNativeCompiler;

pub fn native_compiler() -> &'static HipNativeCompiler {
    &HIP_NATIVE_COMPILER
}

pub(crate) fn native_launch_constraints(
    target: &DeviceDescription<Hip>,
    arena: &mut seismic_lang::expr::ExprArena,
    launch: &seismic_ir::schedule::Launch<Hip>,
    locals: &seismic_ir::storage::LaunchLocalLayout,
    _kernel: &seismic_ir::kernel::Kernel<Hip>,
    native: &seismic_native_target::NativeKernelDescription<Hip>,
) -> Vec<seismic_lang::expr::BoolExpr> {
    let specs = target.device_info();
    let threads = arena.nat_product(&launch.workgroup);
    let blocks = arena.nat_product(&launch.grid);
    let one = arena.nat(1);
    let resident =
        active_blocks_expression(arena, &native.properties, threads, locals.workgroup_bytes);
    let compute_units = arena.nat(specs.properties.units.get());
    let capacity = arena.nat_mul(compute_units, resident);
    let mut constraints = vec![arena.nat_cmp(seismic_lang::expr::CmpOp::Ge, resident, one)];
    if launch.descriptor == HipLaunchMode::CooperativeGrid {
        constraints.push(arena.nat_cmp(seismic_lang::expr::CmpOp::Le, blocks, capacity));
    }
    constraints
}

/// HIP exposes no addressable resources beyond ordinary memory spaces (no
/// tensor memory analogue on RDNA4).
pub(crate) fn addressable_resources(_specs: &HipDeviceInfo) -> Vec<AddressableResourceClass> {
    Vec::new()
}

pub(crate) fn semantic_intrinsic_requirements(
    _target: &DeviceDescription<Hip>,
    _arena: &mut seismic_lang::expr::ExprArena,
    signature: &seismic_lang::registry::IntrinsicSignature,
    _parallel_extent: seismic_lang::expr::NatExpr,
) -> seismic_ir::kernel::ops::SemanticIntrinsicLaunchRequirements {
    if Some(signature.capability) != capability::capability_id_opt(capability::SUBGROUP)
        && Some(signature.capability) != capability::capability_id_opt(capability::MATRIX)
    {
        panic!("HIP static capability registry passed a foreign intrinsic to its requirements hook")
    }
    seismic_ir::kernel::ops::SemanticIntrinsicLaunchRequirements {
        required_mode: None,
        required_workgroup: None,
    }
}

pub(crate) fn lower_semantic_intrinsic(
    _target: &DeviceDescription<Hip>,
    _domain: &seismic_ir::kernel::ops::SegmentLaunchDomain,
    call: seismic_ir::kernel::ops::SemanticIntrinsicCall<'_>,
    sink: &mut seismic_ir::kernel::ops::SemanticIntrinsicSink<'_, '_, Hip>,
) {
    use seismic_ir::kernel::ops::{IntrinsicResources, SemanticIntrinsicOperand};
    use seismic_lang::intrinsics::ReduceOp;

    if !capability::emitted_intrinsics().contains(&call.signature.id) {
        panic!("HIP semantic lowering received an intrinsic absent from its native emitter set")
    }
    let resources = IntrinsicResources {
        workgroup_bytes: None,
        participant_bytes: None,
        register_bytes: None,
        requires_subgroup: true,
    };
    let scalar_dtype = |what: &str| match call.operands.first() {
        Some(SemanticIntrinsicOperand::Scalar(value)) => value.dtype(),
        _ => panic!("registered HIP {what} has no scalar operand"),
    };
    if Some(call.signature.capability) == capability::capability_id_opt(capability::SUBGROUP) {
        let operation = match call.signature.name {
            "lane_index" => HipIntrinsic::LaneIndex,
            "shuffle" => HipIntrinsic::Shuffle {
                dtype: scalar_dtype("shuffle"),
            },
            "simd_sum" => HipIntrinsic::SubgroupReduce {
                op: ReduceOp::Sum,
                dtype: scalar_dtype("subgroup reduction"),
            },
            "simd_max" => HipIntrinsic::SubgroupReduce {
                op: ReduceOp::Max,
                dtype: scalar_dtype("subgroup reduction"),
            },
            "simd_min" => HipIntrinsic::SubgroupReduce {
                op: ReduceOp::Min,
                dtype: scalar_dtype("subgroup reduction"),
            },
            _ => panic!("HIP subgroup registry contains an unimplemented semantic intrinsic"),
        };
        sink.emit(operation, resources, None);
        return;
    }
    if Some(call.signature.capability) == capability::capability_id_opt(capability::MATRIX) {
        let destination = call
            .destination
            .unwrap_or_else(|| panic!("registered HIP matrix intrinsic has no owned destination"));
        let a = sink.readable(call.operands[0].clone());
        let b = sink.readable(call.operands[1].clone());
        let elem = match &call.operands[0] {
            SemanticIntrinsicOperand::Readable(place) => {
                seismic_lang::registry::representation_info(place.representation()).decoded
            }
            _ => panic!("registered HIP matrix intrinsic has no readable left operand"),
        };
        let operation = match call.signature.name {
            "matmul" => HipIntrinsic::MatrixMatmul {
                elem,
                a,
                b,
                destination: sink.writable(SemanticIntrinsicOperand::Writable(destination.clone())),
            },
            "matmul_add" => HipIntrinsic::MatrixMatmulAdd {
                elem,
                a,
                b,
                c: sink.readable(call.operands[2].clone()),
                destination: sink.writable(SemanticIntrinsicOperand::Writable(destination.clone())),
            },
            _ => panic!("HIP matrix registry contains an unimplemented semantic intrinsic"),
        };
        sink.emit(operation, resources, Some(destination));
        return;
    }
    panic!("HIP semantic lowering received an intrinsic from another capability namespace")
}

impl seismic_native_target::NativeCompiler<Hip> for HipNativeCompiler {
    type Context = HipPrograms;
    type Candidate = NativeCandidate;
    type Handle = CompiledKernel;
    fn form(
        &self,
        programs: &Self::Context,
        target: &DeviceDescription<Hip>,
        kernel: &seismic_ir::kernel::Kernel<Hip>,
        layout: &seismic_ir::physical_target::KernelEmissionLayout,
    ) -> Result<Self::Candidate, NativeCompilationError> {
        compile::compile_kernel(programs, target, kernel, layout)
    }
    fn reflect(
        &self,
        target: &DeviceDescription<Hip>,
        kernel: &seismic_ir::kernel::Kernel<Hip>,
        _layout: &seismic_ir::physical_target::KernelEmissionLayout,
        candidate: Self::Candidate,
    ) -> Result<NativeKernelReflection<Hip, Self::Handle>, NativeCompilationError> {
        let reflection_started = Instant::now();
        let (program, position) = candidate.formed.entry(&candidate.entry);
        let program = program.clone();
        let context = program.program().context().clone();
        let function = program.program().function(position);
        let attribute = |key| {
            crate::driver::function_attribute(&context, function, key)
                .map_err(|error| NativeCompilationError::ToolchainFailure(error.to_string()))
        };
        let nonnegative = |name: &str, value: i32| {
            u64::try_from(value).map_err(|_| {
                NativeCompilationError::MalformedToolchainOutput(format!(
                    "HIP function reports negative {name}: {value}"
                ))
            })
        };
        use function_attribute as key;
        let max_threads = nonnegative(
            "maximum threads per block",
            attribute(key::MAX_THREADS_PER_BLOCK)?,
        )?;
        let static_shared = nonnegative("static shared bytes", attribute(key::SHARED_SIZE_BYTES)?)?;
        let local_bytes = nonnegative(
            "private (scratch) bytes per thread",
            attribute(key::LOCAL_SIZE_BYTES)?,
        )?;
        let registers = nonnegative("registers per thread", attribute(key::NUM_REGS)?)?;
        let max_dynamic_shared = nonnegative(
            "maximum dynamic shared bytes",
            attribute(key::MAX_DYNAMIC_SHARED_SIZE_BYTES)?,
        )?;
        if max_threads == 0 {
            return Err(NativeCompilationError::MalformedToolchainOutput(
                "HIP function reflection omitted its maximum block size".into(),
            ));
        }
        // ROCm reports NUM_REGS as the kernel's VGPR count; a code object
        // whose metadata omits it reports zero, which is not an exact count.
        let registers = if registers == 0 {
            NativeResourceUsage::EnforcedUpperBound(profile::MAX_REGISTERS_PER_THREAD)
        } else {
            NativeResourceUsage::Exact(registers)
        };
        let max_threads_u32 = u32::try_from(max_threads).map_err(|_| {
            NativeCompilationError::MalformedToolchainOutput(
                "HIP function maximum threads exceed u32".into(),
            )
        })?;
        let occupancy =
            occupancy_relation(&context, function, max_threads_u32, max_dynamic_shared)?;
        let overflow = || {
            NativeCompilationError::MalformedToolchainOutput(
                "HIP occupancy metadata size exceeds u64".into(),
            )
        };
        let mut occupancy_metadata =
            u64::try_from(std::mem::size_of_val(&occupancy)).map_err(|_| overflow())?;
        for block in &occupancy.blocks {
            let fixed = u64::try_from(std::mem::size_of_val(block)).map_err(|_| overflow())?;
            let regimes = u64::try_from(block.regimes.len())
                .ok()
                .and_then(|count| count.checked_mul(std::mem::size_of::<(u64, u32)>() as u64))
                .ok_or_else(overflow)?;
            occupancy_metadata = occupancy_metadata
                .checked_add(fixed)
                .and_then(|total| total.checked_add(regimes))
                .ok_or_else(overflow)?;
        }
        let mut modes = vec![HipLaunchMode::Independent];
        if target.device_info().properties.cooperative_launch.holds() {
            modes.push(HipLaunchMode::CooperativeGrid);
        }
        let handle = CompiledKernel {
            program,
            function: position,
            layout: candidate.layout,
            configured_dynamic_shared_bytes: candidate.configured_dynamic_shared_bytes,
        };
        let description = NativeKernelDescription {
            identity: NativeKernelIdentity {
                compatibility: target.compatibility_identity().clone(),
                artifact_digest: candidate.artifact_digest,
            },
            abi: target.kernel_abi_layout(kernel),
            launch: NativeLaunchDomain {
                modes,
                subgroup_width: Some(capability::subgroup::WARP_LANES),
                cluster: NativeClusterDomain::NotApplicable,
                max_grid: target.limits().max_grid,
                max_workgroup_size: target.limits().max_workgroup_size,
                max_workgroup_threads: max_threads,
                max_dynamic_local_bytes: max_dynamic_shared,
            },
            resources: NativeResources {
                registers_per_participant: registers,
                spill_bytes_per_participant: NativeResourceUsage::Exact(local_bytes),
                static_local_bytes: NativeResourceUsage::Exact(static_shared),
            },
            numerics: HipNumericalMode,
            numerical_identity: NativeNumericalModeIdentity {
                fingerprint: Sha256::digest(b"seismic-hip-hiprtc-cxx-rn-no-ftz-no-contract-v1")
                    .into(),
            },
            properties: occupancy,
        };
        let metrics = NativeArtifactMetrics {
            compilation_ns: candidate
                .compilation_ns
                .checked_add(
                    u64::try_from(reflection_started.elapsed().as_nanos()).unwrap_or(u64::MAX),
                )
                .unwrap_or(u64::MAX),
            code_bytes: candidate.image_bytes,
            metadata_bytes: candidate
                .metadata_bytes
                .checked_add(occupancy_metadata)
                .ok_or_else(|| {
                    NativeCompilationError::MalformedToolchainOutput(
                        "HIP native metadata size exceeds u64".into(),
                    )
                })?,
        };
        Ok(NativeKernelReflection::new(handle, description, metrics))
    }
}

impl seismic_ir::identity::CanonicalIdentity for HipLaunchMode {
    fn encode_identity(&self, out: &mut seismic_ir::identity::StructureDigest) {
        out.bytes(match self {
            Self::Independent => b"independent",
            Self::CooperativeGrid => b"cooperative-grid",
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The live device opens, reports a wave32 RDNA architecture, and its
    /// toolchain forms and loads a trivial HIP kernel.
    #[test]
    fn live_device_opens_and_forms_a_kernel() {
        let Some((_exclusive, opened)) = test_device() else {
            return;
        };
        let info = &opened.info;
        eprintln!(
            "HIP device {}: {} (cc {}, driver {}, {} CUs, {} bytes)",
            info.device_ordinal,
            info.gcn_arch_name,
            info.compute_capability,
            info.driver_api,
            info.properties.units.get(),
            info.global_memory_bytes,
        );
        assert!(info.gcn_arch_name.starts_with("gfx"));
        assert_eq!(info.properties.subgroup_width.get(), 32);
        let programs = test_programs(&opened);
        let entry = seismic_native_target::ProgramEntry::named("seismic_hip_live_probe");
        let source = seismic_native_target::ProgramSource {
            text: "extern \"C\" __global__ void seismic_hip_live_probe(unsigned* out) { \
                   out[threadIdx.x] = threadIdx.x * 3u; }"
                .into(),
            entries: vec![entry.clone()],
        };
        let formed = programs
            .form(std::slice::from_ref(&source))
            .expect("HIPRTC forms the probe kernel")
            .pop()
            .expect("one formed program");
        let (module, function) = formed.program(&entry);
        assert!(module.image_bytes() > 0);
        assert!(module.max_threads_per_block(function) >= 256);
    }
}
