//! HIPRTC: the runtime compiler that forms HIP C++ kernels directly into
//! AMD HSACO code objects for the opened device's exact GCN/RDNA architecture
//! (for example `gfx1201` on Radeon AI PRO R9700 / RDNA4).
//!
//! `libhiprtc.so` is loaded dynamically via `libloading` so this crate builds
//! on hosts without ROCm and reports [`ToolchainUnavailable`] only at runtime
//! when HIP compilation is requested.

use libloading::Library;
use seismic_native_target::ToolchainUnavailable;
use std::ffi::{c_char, c_int, CStr, CString};
use std::path::{Path, PathBuf};
use std::sync::{Arc, OnceLock};

type HiprtcResult = c_int;
type Program = *mut std::ffi::c_void;

/// Environment setting naming the directory that holds `libhiprtc.so`,
/// overriding the installation's runtime directory and `/opt/rocm/lib`.
pub const DIRECTORY_SETTING: &str = "SEISMIC_HIPRTC_DIRECTORY";

/// The installation directory, beside `bin/`, that may hold a bundled HIPRTC.
const RUNTIME_DIRECTORY: &str = "runtime";

struct Hiprtc {
    error_string: unsafe extern "C" fn(HiprtcResult) -> *const c_char,
    create: unsafe extern "C" fn(
        *mut Program,
        *const c_char,
        *const c_char,
        c_int,
        *const *const c_char,
        *const *const c_char,
    ) -> HiprtcResult,
    destroy: unsafe extern "C" fn(*mut Program) -> HiprtcResult,
    compile: unsafe extern "C" fn(Program, c_int, *const *const c_char) -> HiprtcResult,
    log_size: unsafe extern "C" fn(Program, *mut usize) -> HiprtcResult,
    log: unsafe extern "C" fn(Program, *mut c_char) -> HiprtcResult,
    code_size: unsafe extern "C" fn(Program, *mut usize) -> HiprtcResult,
    code: unsafe extern "C" fn(Program, *mut c_char) -> HiprtcResult,
    add_name_expression: unsafe extern "C" fn(Program, *const c_char) -> HiprtcResult,
    get_lowered_name:
        unsafe extern "C" fn(Program, *const c_char, *mut *const c_char) -> HiprtcResult,
    /// `(major, minor)` as reported by `hiprtcVersion`.
    release: (u32, u32),
    /// Discovered ROCm include directory (e.g. `/opt/rocm/include`), if any.
    include_dir: Option<PathBuf>,
    _library: Library,
}

// Function pointers into `libhiprtc.so`, kept alive for the lifetime of `Hiprtc`.
// HIPRTC programs are created and destroyed per compilation.
unsafe impl Send for Hiprtc {}
unsafe impl Sync for Hiprtc {}

static HIPRTC: OnceLock<Result<Arc<Hiprtc>, ToolchainUnavailable>> = OnceLock::new();

#[cfg(target_os = "windows")]
const LIBRARY_NAMES: &[&str] = &["hiprtc0700.dll", "hiprtc0600.dll", "hiprtc.dll"];

#[cfg(not(target_os = "windows"))]
const LIBRARY_NAMES: &[&str] = &["libhiprtc.so", "libhiprtc.so.7", "libhiprtc.so.6"];

fn candidate_directories() -> Vec<PathBuf> {
    let mut dirs = Vec::new();
    if let Some(dir) = std::env::var_os(DIRECTORY_SETTING) {
        dirs.push(PathBuf::from(dir));
        return dirs;
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(root) = exe.parent().and_then(Path::parent) {
            dirs.push(root.join(RUNTIME_DIRECTORY));
        }
    }
    if let Some(rocm) = std::env::var_os("ROCM_PATH") {
        dirs.push(PathBuf::from(rocm).join("lib"));
    }
    #[cfg(not(target_os = "windows"))]
    {
        dirs.push(PathBuf::from("/opt/rocm/lib"));
    }
    dirs
}

fn discover_include_dir(loaded_path: Option<&Path>) -> Option<PathBuf> {
    if let Some(rocm) = std::env::var_os("ROCM_PATH") {
        let candidate = PathBuf::from(rocm).join("include");
        if candidate.is_dir() {
            return Some(candidate);
        }
    }
    if let Some(path) = loaded_path {
        if let Some(parent) = path.parent().and_then(Path::parent) {
            let candidate = parent.join("include");
            if candidate.is_dir() {
                return Some(candidate);
            }
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        let opt = PathBuf::from("/opt/rocm/include");
        if opt.is_dir() {
            return Some(opt);
        }
    }
    None
}

fn open_hiprtc_library() -> Result<(Option<PathBuf>, String, Library), ToolchainUnavailable> {
    let dirs = candidate_directories();
    let mut last_dir = PathBuf::from("/opt/rocm/lib");
    let mut last_error: Option<(String, PathBuf, String)> = None;

    for dir in &dirs {
        last_dir = dir.clone();
        for &name in LIBRARY_NAMES {
            let path = dir.join(name);
            if !path.is_file() {
                continue;
            }
            match unsafe { Library::new(&path) } {
                Ok(library) => return Ok((Some(path), name.to_owned(), library)),
                Err(error) => {
                    last_error = Some((name.to_owned(), path, error.to_string()));
                }
            }
        }
    }

    // Fallback to ambient dynamic loader search when DIRECTORY_SETTING is not explicitly forcing one dir.
    if std::env::var_os(DIRECTORY_SETTING).is_none() {
        for &name in LIBRARY_NAMES {
            if let Ok(library) = unsafe { Library::new(name) } {
                return Ok((None, name.to_owned(), library));
            }
        }
    }

    if let Some((library, path, reason)) = last_error {
        return Err(ToolchainUnavailable::Unusable {
            library,
            path,
            reason,
        });
    }

    Err(ToolchainUnavailable::Missing {
        library: LIBRARY_NAMES[0].to_owned(),
        directory: last_dir,
    })
}

fn load_hiprtc() -> Result<Hiprtc, ToolchainUnavailable> {
    let (loaded_path, library_file, library) = open_hiprtc_library()?;
    let diag_path = loaded_path
        .clone()
        .unwrap_or_else(|| PathBuf::from(&library_file));
    macro_rules! symbol {
        ($name:literal) => {
            *unsafe { library.get(concat!($name, "\0").as_bytes()) }.map_err(|error| {
                ToolchainUnavailable::Unusable {
                    library: library_file.clone(),
                    path: diag_path.clone(),
                    reason: format!("{}: {error}", $name),
                }
            })?
        };
    }
    let version: unsafe extern "C" fn(*mut c_int, *mut c_int) -> HiprtcResult =
        symbol!("hiprtcVersion");
    let (mut major, mut minor) = (0, 0);
    if unsafe { version(&mut major, &mut minor) } != 0 {
        return Err(ToolchainUnavailable::Unusable {
            library: library_file,
            path: diag_path,
            reason: "hiprtcVersion failed".into(),
        });
    }
    let (Ok(major), Ok(minor)) = (u32::try_from(major), u32::try_from(minor)) else {
        return Err(ToolchainUnavailable::Unusable {
            library: library_file,
            path: diag_path,
            reason: format!("hiprtcVersion returned negative release {major}.{minor}"),
        });
    };
    let include_dir = discover_include_dir(loaded_path.as_deref());
    Ok(Hiprtc {
        error_string: symbol!("hiprtcGetErrorString"),
        create: symbol!("hiprtcCreateProgram"),
        destroy: symbol!("hiprtcDestroyProgram"),
        compile: symbol!("hiprtcCompileProgram"),
        log_size: symbol!("hiprtcGetProgramLogSize"),
        log: symbol!("hiprtcGetProgramLog"),
        code_size: symbol!("hiprtcGetCodeSize"),
        code: symbol!("hiprtcGetCode"),
        add_name_expression: symbol!("hiprtcAddNameExpression"),
        get_lowered_name: symbol!("hiprtcGetLoweredName"),
        release: (major, minor),
        include_dir,
        _library: library,
    })
}

impl Hiprtc {
    fn get() -> Result<Arc<Self>, ToolchainUnavailable> {
        HIPRTC
            .get_or_init(|| load_hiprtc().map(Arc::new))
            .clone()
    }

    fn describe(&self, result: HiprtcResult) -> String {
        let text = unsafe { (self.error_string)(result) };
        if text.is_null() {
            format!("HIPRTC error {result}")
        } else {
            unsafe { CStr::from_ptr(text) }
                .to_string_lossy()
                .into_owned()
        }
    }

    fn check(&self, result: HiprtcResult, operation: &'static str) -> Result<(), HiprtcError> {
        if result == 0 {
            Ok(())
        } else {
            Err(HiprtcError::Call {
                operation,
                message: self.describe(result),
            })
        }
    }
}

/// A failed native HIP formation.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum HiprtcError {
    Unavailable(ToolchainUnavailable),
    /// The device's GCN/RDNA architecture is unsupported.
    UnsupportedArchitecture {
        architecture: String,
    },
    /// HIPRTC rejected the source; `log` is its program log.
    Compilation {
        log: String,
    },
    /// A HIPRTC API call other than compilation failed.
    Call {
        operation: &'static str,
        message: String,
    },
}

impl std::fmt::Display for HiprtcError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Unavailable(error) => write!(f, "HIPRTC is unavailable: {error}"),
            Self::UnsupportedArchitecture { architecture } => {
                write!(f, "architecture {architecture} is not supported by HIPRTC")
            }
            Self::Compilation { log } => write!(f, "HIPRTC compilation failed:\n{log}"),
            Self::Call { operation, message } => write!(f, "HIPRTC {operation}: {message}"),
        }
    }
}

impl std::error::Error for HiprtcError {}

/// Options fixed for every native HIP formation. Numerics-changing defaults
/// are pinned to IEEE-preserving values (`-ffp-contract=off`); kernels use
/// explicit `__fmaf_rn` where their numerical contract allows.
pub const COMPILE_OPTIONS: &[&str] = &[
    "-std=c++17",
    "-ffp-contract=off",
    "-Wno-pragma-once-outside-header",
];

/// Everything about one HIPRTC formation that determines its HSACO output
/// besides the source: the compiler release, the offload architecture, and the
/// fixed compile options.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Formation {
    pub release: (u32, u32),
    pub gcn_arch: String,
    pub options: &'static [&'static str],
}

impl Formation {
    pub fn new(release: (u32, u32), gcn_arch: impl Into<String>) -> Self {
        Self {
            release,
            gcn_arch: gcn_arch.into(),
            options: COMPILE_OPTIONS,
        }
    }
}

impl std::fmt::Display for Formation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "hiprtc {}.{};{};{}",
            self.release.0,
            self.release.1,
            self.gcn_arch,
            self.options.join(" ")
        )
    }
}

/// Guaranteed architecture macros defined during HIP device compilation.
pub const ARCHITECTURE_MACROS: [&str; 5] = [
    "__HIP_DEVICE_COMPILE__",
    "__GFX9__",
    "__GFX10__",
    "__GFX11__",
    "__GFX12__",
];

/// [`ARCHITECTURE_MACROS`] as `gcn_arch`'s HIPRTC target defines them.
pub fn architecture_macros(gcn_arch: &str) -> Vec<(&'static str, u32)> {
    let mut macros = vec![("__HIP_DEVICE_COMPILE__", 1)];
    if gcn_arch.starts_with("gfx12") {
        macros.push(("__GFX12__", 1));
    } else if gcn_arch.starts_with("gfx11") {
        macros.push(("__GFX11__", 1));
    } else if gcn_arch.starts_with("gfx10") {
        macros.push(("__GFX10__", 1));
    } else if gcn_arch.starts_with("gfx9") {
        macros.push(("__GFX9__", 1));
    }
    macros
}

/// A compiled HSACO code object and the formation that produced it.
pub struct Hsaco {
    pub image: Vec<u8>,
    pub formation: Formation,
    /// Linker symbols in the same order as the requested name expressions.
    pub lowered_names: Vec<String>,
}

/// The formation HIPRTC applies for `gcn_arch`, without compiling.
pub fn formation(gcn_arch: &str) -> Result<Formation, HiprtcError> {
    if gcn_arch.is_empty() {
        return Err(HiprtcError::UnsupportedArchitecture {
            architecture: gcn_arch.to_owned(),
        });
    }
    let hiprtc = Hiprtc::get().map_err(HiprtcError::Unavailable)?;
    Ok(Formation::new(hiprtc.release, gcn_arch))
}

/// The `(major, minor)` release of the loaded `libhiprtc.so`.
pub fn release() -> Result<(u32, u32), HiprtcError> {
    Hiprtc::get()
        .map(|hiprtc| hiprtc.release)
        .map_err(HiprtcError::Unavailable)
}

/// Compile HIP C++ `source` into an HSACO code object for `gcn_arch` (e.g.
/// `"gfx1201"`), requesting each kernel by C++ name expression (plain
/// `extern "C"` name or template instantiation).
pub fn compile_named(
    source: &str,
    name: &str,
    gcn_arch: &str,
    expressions: &[&str],
) -> Result<Hsaco, HiprtcError> {
    compile_named_with_headers(source, name, gcn_arch, expressions, &[])
}

/// [`compile_named`] with additional virtual headers `(include_name, contents)`
/// passed directly to `hiprtcCreateProgram`.
pub fn compile_named_with_headers(
    source: &str,
    name: &str,
    gcn_arch: &str,
    expressions: &[&str],
    headers: &[(&str, &str)],
) -> Result<Hsaco, HiprtcError> {
    Hiprtc::get()
        .map_err(HiprtcError::Unavailable)?
        .compile(source, name, gcn_arch, expressions, headers)
}

impl Hiprtc {
    fn compile(
        &self,
        source: &str,
        name: &str,
        gcn_arch: &str,
        expressions: &[&str],
        headers: &[(&str, &str)],
    ) -> Result<Hsaco, HiprtcError> {
        if gcn_arch.is_empty() {
            return Err(HiprtcError::UnsupportedArchitecture {
                architecture: gcn_arch.to_owned(),
            });
        }
        let source_c = CString::new(source).map_err(|_| HiprtcError::Compilation {
            log: "native HIP source contains a NUL byte".into(),
        })?;
        let name_c = CString::new(name).map_err(|_| HiprtcError::Compilation {
            log: "native HIP source name contains a NUL byte".into(),
        })?;
        let header_names_c: Vec<CString> = headers
            .iter()
            .map(|(hname, _)| {
                CString::new(*hname).map_err(|_| HiprtcError::Compilation {
                    log: "native HIP header name contains a NUL byte".into(),
                })
            })
            .collect::<Result<_, _>>()?;
        let header_bodies_c: Vec<CString> = headers
            .iter()
            .map(|(_, body)| {
                CString::new(*body).map_err(|_| HiprtcError::Compilation {
                    log: "native HIP header body contains a NUL byte".into(),
                })
            })
            .collect::<Result<_, _>>()?;
        let header_name_ptrs: Vec<*const c_char> =
            header_names_c.iter().map(|s| s.as_ptr()).collect();
        let header_body_ptrs: Vec<*const c_char> =
            header_bodies_c.iter().map(|s| s.as_ptr()).collect();

        let mut program: Program = std::ptr::null_mut();
        self.check(
            unsafe {
                (self.create)(
                    &mut program,
                    source_c.as_ptr(),
                    name_c.as_ptr(),
                    headers.len() as c_int,
                    if header_body_ptrs.is_empty() {
                        std::ptr::null()
                    } else {
                        header_body_ptrs.as_ptr()
                    },
                    if header_name_ptrs.is_empty() {
                        std::ptr::null()
                    } else {
                        header_name_ptrs.as_ptr()
                    },
                )
            },
            "program creation",
        )?;

        struct Owned<'a>(&'a Hiprtc, Program);
        impl Drop for Owned<'_> {
            fn drop(&mut self) {
                unsafe { (self.0.destroy)(&mut self.1) };
            }
        }
        let owned = Owned(self, program);

        let expr_c: Vec<CString> = expressions
            .iter()
            .map(|expr| {
                CString::new(*expr).map_err(|_| HiprtcError::Compilation {
                    log: "native kernel name expression contains a NUL byte".into(),
                })
            })
            .collect::<Result<_, _>>()?;
        let mut seen = std::collections::HashSet::with_capacity(expr_c.len());
        for expr in &expr_c {
            if seen.insert(expr.as_bytes()) {
                self.check(
                    unsafe { (self.add_name_expression)(owned.1, expr.as_ptr()) },
                    "add name expression",
                )?;
            }
        }

        let arch_opt =
            CString::new(format!("--offload-arch={gcn_arch}")).map_err(|_| {
                HiprtcError::UnsupportedArchitecture {
                    architecture: gcn_arch.to_owned(),
                }
            })?;
        let mut owned_opts: Vec<CString> = Vec::with_capacity(COMPILE_OPTIONS.len() + 2);
        owned_opts.push(arch_opt);
        for &opt in COMPILE_OPTIONS {
            owned_opts.push(CString::new(opt).expect("compile option has no NUL"));
        }
        if let Some(ref inc) = self.include_dir {
            if let Ok(opt) = CString::new(format!("-I{}", inc.display())) {
                owned_opts.push(opt);
            }
        }
        let opt_ptrs: Vec<*const c_char> = owned_opts.iter().map(|s| s.as_ptr()).collect();

        let status =
            unsafe { (self.compile)(owned.1, opt_ptrs.len() as c_int, opt_ptrs.as_ptr()) };
        if status != 0 {
            let mut size = 0usize;
            unsafe { (self.log_size)(owned.1, &mut size) };
            let mut log = vec![0u8; size.max(1)];
            unsafe { (self.log)(owned.1, log.as_mut_ptr().cast()) };
            let end = log.iter().position(|b| *b == 0).unwrap_or(log.len());
            let raw_log = String::from_utf8_lossy(&log[..end]);
            let trimmed = raw_log.trim();
            return Err(HiprtcError::Compilation {
                log: if trimmed.is_empty() {
                    self.describe(status)
                } else {
                    format!("{trimmed}\n({})", self.describe(status))
                },
            });
        }

        let lowered_names = expr_c
            .iter()
            .map(|expr| {
                let mut lowered = std::ptr::null();
                self.check(
                    unsafe { (self.get_lowered_name)(owned.1, expr.as_ptr(), &mut lowered) },
                    "lowered name lookup",
                )?;
                if lowered.is_null() {
                    return Err(HiprtcError::Call {
                        operation: "lowered name lookup",
                        message: "HIPRTC returned a null lowered name".into(),
                    });
                }
                Ok(unsafe { CStr::from_ptr(lowered) }
                    .to_string_lossy()
                    .into_owned())
            })
            .collect::<Result<Vec<_>, _>>()?;

        let mut size = 0usize;
        self.check(
            unsafe { (self.code_size)(owned.1, &mut size) },
            "HSACO size",
        )?;
        let mut image = vec![0u8; size];
        self.check(
            unsafe { (self.code)(owned.1, image.as_mut_ptr().cast()) },
            "HSACO read",
        )?;
        if seismic_native_target::process::ProcessMemory::PEAK_IS_SAMPLED {
            seismic_native_target::process::ProcessMemory::footprint_now();
        }
        Ok(Hsaco {
            image,
            formation: Formation::new(self.release, gcn_arch),
            lowered_names,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formation_formats_arch_and_options() {
        let f = Formation::new((9, 0), "gfx1201");
        assert_eq!(f.to_string(), "hiprtc 9.0;gfx1201;-std=c++17 -ffp-contract=off");
    }

    #[test]
    fn hiprtc_compiles_trivial_gfx1201_kernel() {
        let Ok(ver) = release() else {
            return;
        };
        assert!(ver.0 > 0);
        let source = r#"
extern "C" __global__ void add_one(unsigned int* out, unsigned int value) {
    out[threadIdx.x] = value + 1u;
}
"#;
        let hsaco = compile_named(source, "add_one.hip", "gfx1201", &["add_one"])
            .expect("HIPRTC compiles trivial gfx1201 kernel");
        assert!(!hsaco.image.is_empty());
        assert_eq!(hsaco.lowered_names, vec!["add_one".to_owned()]);
    }
}
