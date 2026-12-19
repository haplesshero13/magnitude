//! HIP's program toolchain ([`HipToolchain`]): compiles HIP C++ source (both
//! authored native implementations and rendered Seismic-IR kernels) via HIPRTC
//! into an HSACO code object for the opened device's `gcnArchName` (for example
//! `gfx1201`), storing the HSACO alongside each requested entry's lowered
//! linker symbol.

use crate::direct::{formation_error, DirectModule};
use crate::executor::Device;
use crate::hiprtc;
use seismic_native_target::{
    Artifact, Declined, NativeCompilationError, ProgramEntry, ProgramSource, ProgramStatistic,
    Toolchain, ToolchainIdentity,
};

pub struct HipToolchain {
    device: Device,
    gcn_arch: String,
    formation: Result<hiprtc::Formation, NativeCompilationError>,
    identity: ToolchainIdentity,
}

impl HipToolchain {
    pub fn new(device: Device, gcn_arch: impl Into<String>) -> Self {
        let gcn_arch = gcn_arch.into();
        let formation = hiprtc::formation(&gcn_arch).map_err(formation_error);
        let material = match &formation {
            Ok(formation) => material(formation),
            Err(error) => format!("hip;{gcn_arch};unavailable: {error:?}"),
        };
        Self {
            device,
            gcn_arch,
            formation,
            identity: ToolchainIdentity {
                namespace: "hip",
                material,
                stored: format!("build {FORMATION_BUILD}"),
            },
        }
    }
}

/// This build's formation code (`build.rs`).
pub const FORMATION_BUILD: &str = env!("SEISMIC_FORMATION_BUILD");

/// Everything besides the source and this build that determines an HSACO.
pub fn material(formation: &hiprtc::Formation) -> String {
    format!("hip;{formation}")
}

/// A HIP program's artifact: its HSACO code object with each entry's name
/// expression and lowered linker name.
pub struct Hsaco {
    names: Vec<(String, String)>,
    image: Vec<u8>,
}

impl Hsaco {
    fn encode(&self) -> Vec<u8> {
        let expressions = self
            .names
            .iter()
            .map(|(expression, _)| expression.as_str())
            .collect::<Vec<_>>();
        let lowered = self
            .names
            .iter()
            .map(|(_, lowered)| lowered.clone())
            .collect::<Vec<_>>();
        pack(&expressions, &lowered, &self.image)
    }
}

impl Artifact for Hsaco {
    const ENCODING: u32 = 1;

    fn decode(bytes: &[u8], _: Option<seismic_native_target::HeldFile>) -> Option<Self> {
        let (names, image) = unpack(bytes)?;
        Some(Self {
            names,
            image: image.to_vec(),
        })
    }
}

impl Toolchain for HipToolchain {
    type Artifact = Hsaco;
    type Program = DirectModule;
    type Pending = Hsaco;

    fn identity(&self) -> &ToolchainIdentity {
        &self.identity
    }

    fn compile(
        &self,
        source: &ProgramSource,
    ) -> Result<(Hsaco, DirectModule), NativeCompilationError> {
        self.formation.as_ref().map_err(Clone::clone)?;
        let compiled = form_program(source, &self.gcn_arch)?;
        let kernels = compiled
            .lowered_names
            .iter()
            .map(String::as_str)
            .collect::<Vec<_>>();
        let program = DirectModule::load(&self.device, &compiled.image, &kernels)?;
        let artifact = Hsaco {
            names: source
                .entries
                .iter()
                .map(|entry| entry.symbol.clone())
                .zip(compiled.lowered_names)
                .collect(),
            image: compiled.image,
        };
        Ok((artifact, program))
    }

    fn artifact(&self, artifact: Hsaco) -> Result<Vec<u8>, NativeCompilationError> {
        Ok(artifact.encode())
    }

    fn load(&self, artifact: &Hsaco, entries: &[ProgramEntry]) -> Result<DirectModule, Declined> {
        let kernels = entries
            .iter()
            .map(|entry| {
                artifact
                    .names
                    .iter()
                    .find(|(expression, _)| *expression == entry.symbol)
                    .map(|(_, lowered)| lowered.as_str())
                    .ok_or_else(|| Declined(format!("the HSACO holds no `{}`", entry.symbol)))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(DirectModule::load(&self.device, &artifact.image, &kernels)?)
    }

    fn statistics(program: &DirectModule, entry: usize) -> &[ProgramStatistic] {
        program.statistics(entry)
    }
}

/// Compile `source` through HIPRTC for `gcn_arch`, returning the HSACO and
/// lowered kernel symbols.
pub fn form_program(
    source: &ProgramSource,
    gcn_arch: &str,
) -> Result<hiprtc::Hsaco, NativeCompilationError> {
    let expressions = source
        .entries
        .iter()
        .map(|entry| entry.symbol.as_str())
        .collect::<Vec<_>>();
    let name = format!("{}.hip", expressions.first().copied().unwrap_or("program"));
    hiprtc::compile_named(&source.text, &name, gcn_arch, &expressions).map_err(formation_error)
}

const MAGIC: &[u8; 8] = b"SHPNAM01";

fn pack(expressions: &[&str], lowered: &[String], hsaco: &[u8]) -> Vec<u8> {
    let mut image = MAGIC.to_vec();
    let count = u32::try_from(expressions.len()).expect("entry count fits u32");
    image.extend_from_slice(&count.to_le_bytes());
    for (expression, lowered) in expressions.iter().zip(lowered) {
        for text in [*expression, lowered.as_str()] {
            image.extend_from_slice(&(text.len() as u32).to_le_bytes());
            image.extend_from_slice(text.as_bytes());
        }
    }
    image.extend_from_slice(hsaco);
    image
}

fn unpack(image: &[u8]) -> Option<(Vec<(String, String)>, &[u8])> {
    fn length(remaining: &mut &[u8]) -> Option<usize> {
        let bytes: [u8; 4] = remaining.get(..4)?.try_into().ok()?;
        *remaining = remaining.get(4..)?;
        Some(u32::from_le_bytes(bytes) as usize)
    }
    fn text(remaining: &mut &[u8]) -> Option<String> {
        let length = length(remaining)?;
        let text = std::str::from_utf8(remaining.get(..length)?)
            .ok()?
            .to_owned();
        *remaining = remaining.get(length..)?;
        Some(text)
    }
    let mut remaining = image.strip_prefix(MAGIC)?;
    let count = length(&mut remaining)?;
    let names = (0..count)
        .map(|_| Some((text(&mut remaining)?, text(&mut remaining)?)))
        .collect::<Option<Vec<_>>>()?;
    (!remaining.is_empty()).then_some((names, remaining))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn packed_hsaco_keeps_each_expressions_lowered_name() {
        let lowered = vec![
            "_Z5probeILi2EEvPf".to_owned(),
            "_Z5probeILi4EEvPf".to_owned(),
        ];
        let image = pack(&["probe<2>", "probe<4>"], &lowered, b"hsaco");
        let (names, hsaco) = unpack(&image).unwrap();
        assert_eq!(hsaco, b"hsaco");
        assert_eq!(
            names,
            vec![
                ("probe<2>".to_owned(), lowered[0].clone()),
                ("probe<4>".to_owned(), lowered[1].clone()),
            ]
        );
        assert_eq!(unpack(&image[..image.len() - 5]), None);
        assert_eq!(unpack(b"not an image"), None);
    }
}
