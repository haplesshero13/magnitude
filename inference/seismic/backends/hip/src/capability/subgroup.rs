//! `hip.subgroup` registry inventory.
//!
//! Authored calls have one construction path: the compiler-owned semantic
//! walker invokes `Hip::lower_semantic_intrinsic`. This module records the
//! signatures the native emitter implements when the language registry declares
//! a `hip.subgroup` capability.

use super::{signature_id_opt, SUBGROUP};
use seismic_lang::ids::IntrinsicId;
use seismic_lang::registry::OperandCategory;
use seismic_lang::types::DType;

/// The subgroup width assumed by RDNA3/RDNA4 wave32 shuffle and butterfly
/// emission.
pub const WARP_LANES: u32 = 32;

const LANE_INDEX: &str = "lane_index";
const SHUFFLE: &str = "shuffle";
const SIMD_SUM: &str = "simd_sum";
const SIMD_MAX: &str = "simd_max";
const SIMD_MIN: &str = "simd_min";

/// The dtypes with native subgroup emission.
pub const ELEMENT_DTYPES: [DType; 3] = [DType::F32, DType::F16, DType::BF16];

/// Every signature implemented by the HIP subgroup emitter that is declared in
/// `seismic_lang::registry`.
pub fn implemented() -> Vec<(Option<DType>, IntrinsicId)> {
    let mut out = Vec::new();
    if let Some(id) = signature_id_opt(SUBGROUP, LANE_INDEX, &[]) {
        out.push((None, id));
    }
    for dtype in ELEMENT_DTYPES {
        if let Some(id) = signature_id_opt(
            SUBGROUP,
            SHUFFLE,
            &[
                OperandCategory::Scalar(dtype),
                OperandCategory::Scalar(DType::I32),
            ],
        ) {
            out.push((Some(dtype), id));
        }
        for name in [SIMD_SUM, SIMD_MAX, SIMD_MIN] {
            if let Some(id) =
                signature_id_opt(SUBGROUP, name, &[OperandCategory::Scalar(dtype)])
            {
                out.push((Some(dtype), id));
            }
        }
    }
    out
}
