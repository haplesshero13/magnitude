//! The closed HIP intrinsic vocabulary and the sealed capability registry.
//!
//! `HipIntrinsic` is the target dialect's intrinsic vocabulary: the only target
//! operations admitted in typed kernel IR for HIP. `subgroup`/`matrix`
//! enumerate any registry rows with native emitter arms; when `BackendName::Hip`
//! operates in native-only mode with no registered Seismic-IR capabilities, the
//! sealed registry assembles cleanly with an empty capability set.

pub mod matrix;
pub mod subgroup;

use crate::Hip;
use seismic_compiler::target::{
    CapabilityRegistration, CompilerRegistry, CompilerRegistryParts, IntrinsicImplementation,
};
use seismic_ir::kernel::ops::LogicalTensorMap;
use seismic_ir::physical_target::{DataTypeSupport, TargetLimits};
use seismic_lang::ids::{CapabilityId, IntrinsicId};
use seismic_lang::intrinsics::ReduceOp;
use seismic_lang::registry::{self, BackendName, OperandCategory};
use seismic_lang::types::DType;
use std::collections::BTreeSet;
use std::sync::OnceLock;

/// The closed HIP intrinsic operation set.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HipIntrinsic {
    /// `hip.subgroup.lane_index: () -> i32` (`__lane_id()`).
    LaneIndex,
    /// `hip.subgroup.shuffle: (T, i32) -> T`, one wave32 lane exchange.
    Shuffle { dtype: DType },
    /// `hip.subgroup.simd_{sum,max,min}: (T) -> T`, 32-lane butterfly.
    SubgroupReduce { op: ReduceOp, dtype: DType },
    /// `hip.matrix.matmul: (a[rows,inner] E, b[inner,columns] E) -> [rows,columns] f32`
    /// into `destination`, wave-collective.
    MatrixMatmul {
        elem: DType,
        a: LogicalTensorMap,
        b: LogicalTensorMap,
        destination: LogicalTensorMap,
    },
    /// `hip.matrix.matmul_add: (a, b, c[rows,columns] E) -> [rows,columns] E`
    /// into `destination`, wave-collective.
    MatrixMatmulAdd {
        elem: DType,
        a: LogicalTensorMap,
        b: LogicalTensorMap,
        c: LogicalTensorMap,
        destination: LogicalTensorMap,
    },
}

/// The namespace names of the two HIP capability families.
pub const SUBGROUP: &str = "subgroup";
pub const MATRIX: &str = "matrix";

/// Optional registry id of a HIP capability namespace.
pub fn capability_id_opt(name: &str) -> Option<CapabilityId> {
    registry::capability(BackendName::Hip, name)
}

/// The registry id of a HIP capability namespace.
pub fn capability_id(name: &str) -> CapabilityId {
    capability_id_opt(name).unwrap_or_else(|| {
        panic!(
            "registry inconsistency: the registry defines no `hip.{name}` capability that seismic-hip implements"
        )
    })
}

/// Optional registry id of one signature of a HIP capability, selected by name
/// and exact operand categories.
pub fn signature_id_opt(
    capability: &str,
    name: &str,
    arguments: &[OperandCategory],
) -> Option<IntrinsicId> {
    let id = capability_id_opt(capability)?;
    registry::intrinsics(id)
        .iter()
        .find(|signature| {
            signature.name == name
                && signature.arguments.len() == arguments.len()
                && signature
                    .arguments
                    .iter()
                    .zip(arguments)
                    .all(|(declared, wanted)| declared.category == *wanted)
        })
        .map(|signature| signature.id)
}

/// The registry id of one signature of a HIP capability, selected by name
/// and exact operand categories.
pub fn signature_id(capability: &str, name: &str, arguments: &[OperandCategory]) -> IntrinsicId {
    signature_id_opt(capability, name, arguments).unwrap_or_else(|| {
        panic!(
            "registry inconsistency: the registry defines no `hip.{capability}.{name}` signature over {arguments:?} that seismic-hip implements"
        )
    })
}

fn subgroup_supported(
    _specs: &crate::profile::HipDeviceInfo,
    limits: &TargetLimits,
    dtypes: &DataTypeSupport,
) -> BTreeSet<IntrinsicId> {
    if limits.subgroup_width != Some(subgroup::WARP_LANES) {
        return BTreeSet::new();
    }
    subgroup::implemented()
        .into_iter()
        .filter(|(dtype, _)| dtype.is_none_or(|dtype| dtypes.scalars.contains(&dtype)))
        .map(|(_, id)| id)
        .collect()
}

fn matrix_supported(
    _specs: &crate::profile::HipDeviceInfo,
    _limits: &TargetLimits,
    dtypes: &DataTypeSupport,
) -> BTreeSet<IntrinsicId> {
    matrix::implemented()
        .into_iter()
        .filter(|id| {
            let signature = registry::intrinsic_signature(*id);
            signature
                .arguments
                .iter()
                .all(|argument| match &argument.category {
                    OperandCategory::Readable { representation, .. } => {
                        dtypes.representations.contains(representation)
                    }
                    _ => true,
                })
        })
        .collect()
}

fn assemble() -> CompilerRegistry<Hip> {
    let mut capabilities = Vec::new();
    if let Some(subgroup_cap) = capability_id_opt(SUBGROUP) {
        let subgroup_ids: Vec<IntrinsicId> = subgroup::implemented()
            .into_iter()
            .map(|(_, id)| id)
            .collect();
        capabilities.push(CapabilityRegistration {
            capability: subgroup_cap,
            implementations: subgroup_ids
                .into_iter()
                .map(|id| IntrinsicImplementation {
                    id,
                    launch_requirements: crate::semantic_intrinsic_requirements,
                    lower: crate::lower_semantic_intrinsic,
                })
                .collect(),
            supported: subgroup_supported,
        });
    }
    if let Some(matrix_cap) = capability_id_opt(MATRIX) {
        let matrix_ids: Vec<IntrinsicId> = matrix::implemented();
        capabilities.push(CapabilityRegistration {
            capability: matrix_cap,
            implementations: matrix_ids
                .into_iter()
                .map(|id| IntrinsicImplementation {
                    id,
                    launch_requirements: crate::semantic_intrinsic_requirements,
                    lower: crate::lower_semantic_intrinsic,
                })
                .collect(),
            supported: matrix_supported,
        });
    }
    CompilerRegistry::assemble(CompilerRegistryParts {
        capabilities,
        native_launch_constraints: crate::native_launch_constraints,
        addressable_resources: crate::addressable_resources,
        emitted_intrinsics: emitted_intrinsics(),
    })
}

pub(crate) fn emitted_intrinsics() -> BTreeSet<IntrinsicId> {
    subgroup::implemented()
        .into_iter()
        .map(|(_, id)| id)
        .chain(matrix::implemented())
        .collect()
}

static REGISTRY: OnceLock<CompilerRegistry<Hip>> = OnceLock::new();

/// The sealed HIP capability registry, assembled once.
pub fn registry() -> &'static CompilerRegistry<Hip> {
    REGISTRY.get_or_init(assemble)
}
