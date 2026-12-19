//! `hip.matrix` registry inventory.
//!
//! Matrix calls are constructed only by the compiler-owned semantic walker.
//! This module names the exact registry rows backed by native HIP emission
//! when the language registry declares a `hip.matrix` capability.

use super::{capability_id_opt, MATRIX};
use seismic_lang::ids::IntrinsicId;
use seismic_lang::registry;

/// Every matrix signature implemented by the native emitter.
pub fn implemented() -> Vec<IntrinsicId> {
    let Some(id) = capability_id_opt(MATRIX) else {
        return Vec::new();
    };
    registry::intrinsics(id)
        .iter()
        .map(|signature| signature.id)
        .collect()
}
