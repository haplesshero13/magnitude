//! PLACEHOLDER: HIP C++ emission for the closed typed kernel IR. Being
//! replaced by a full emitter; until then every planned kernel is refused.

use crate::Hip;
use seismic_ir::kernel::Kernel;
use seismic_ir::physical_target::KernelEmissionLayout;
use seismic_native_target::{DeviceDescription, NativeCompilationError};

pub(crate) struct EmittedSource {
    pub source: String,
    pub entry: String,
}

pub(crate) fn emit(
    _target: &DeviceDescription<Hip>,
    _kernel: &Kernel<Hip>,
    _layout: &KernelEmissionLayout,
) -> Result<EmittedSource, NativeCompilationError> {
    Err(NativeCompilationError::ToolchainFailure(
        "HIP Seismic-IR emission is not yet implemented".into(),
    ))
}
