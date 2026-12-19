//! Formation and execution of HIP native implementations: HIPRTC to HSACO for
//! the opened device, launched on the device's stream or replayed through HIP
//! graphs.

use crate::buffer::Buffer;
use crate::driver::{self, DriverError, Event, Handle, JitError, Module};
use crate::executor::{Device, PooledEvent};
use crate::hiprtc::HiprtcError;
use crate::peer::{BatchOpKind, PeerFunction};
use seismic_compiler::direct_launch::{DirectLaunchRequest, LaunchGrid, ValidatedLaunch};
use seismic_compiler::errors::ExecutionError;
use seismic_compiler::graph_cost::GraphCensus;
use seismic_native_target::{NativeCompilationError, ProgramStatistic, StatisticValue};
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

// hipFuncGetAttribute / hipFuncSetAttribute keys (verified on ROCm 10.2).
const MAX_THREADS_PER_BLOCK: i32 = 0;
const SHARED_SIZE_BYTES: i32 = 1;
const LOCAL_SIZE_BYTES: i32 = 3;
const NUM_REGS: i32 = 4;
const MAX_DYNAMIC_SHARED_SIZE_BYTES: i32 = 8;

/// The kernel functions of one HIP program, loaded on one device.
pub struct DirectModule {
    module: Arc<Module>,
    functions: Vec<DirectFunction>,
    image_bytes: u64,
    edge: driver::Edge,
}

struct DirectFunction {
    raw: Handle,
    max_threads: u64,
    static_shared: u64,
    statistics: Vec<ProgramStatistic>,
    dynamic_shared_limit: AtomicU64,
    dynamic_shared_raise: Mutex<()>,
}

unsafe impl Send for DirectModule {}
unsafe impl Sync for DirectModule {}

pub(crate) fn formation_error(error: HiprtcError) -> NativeCompilationError {
    match error {
        HiprtcError::Unavailable(reason) => NativeCompilationError::ToolchainUnavailable(reason),
        HiprtcError::UnsupportedArchitecture { architecture } => {
            NativeCompilationError::UnsupportedArchitecture {
                architecture,
                supported: Vec::new(),
            }
        }
        HiprtcError::Compilation { log } => NativeCompilationError::ToolchainFailure(log),
        call @ HiprtcError::Call { .. } => {
            NativeCompilationError::ToolchainFailure(call.to_string())
        }
    }
}

fn jit_error(error: JitError) -> NativeCompilationError {
    NativeCompilationError::ToolchainFailure(jit_report(error))
}

pub(crate) fn jit_report(error: JitError) -> String {
    match error {
        JitError::Toolchain { error, log } => format!("{error}\n{log}"),
        JitError::Driver(error) => error.to_string(),
        JitError::MalformedImage(message) => message,
    }
}

fn driver_failure(error: DriverError) -> NativeCompilationError {
    NativeCompilationError::ToolchainFailure(error.to_string())
}

fn submission(error: DriverError) -> ExecutionError {
    crate::executor::submission_error(error)
}

impl DirectModule {
    pub fn programmatic(&self) -> bool {
        self.edge == driver::Edge::Programmatic
    }

    /// Load an HSACO image and each named kernel of it, in order.
    pub(crate) fn load(
        device: &Device,
        image: &[u8],
        kernels: &[&str],
    ) -> Result<Self, NativeCompilationError> {
        let context = device.context();
        if kernels.is_empty() {
            return Err(NativeCompilationError::MalformedToolchainOutput(
                "native HIP module has no kernels".into(),
            ));
        }
        let (module, raw_functions) =
            driver::load_module(context, image, kernels).map_err(jit_error)?;
        let mut functions = Vec::with_capacity(raw_functions.len());
        for raw in raw_functions {
            let attribute = |key| {
                driver::function_attribute(context, raw, key)
                    .map_err(driver_failure)
                    .map(|value| {
                        u64::try_from(value)
                            .expect("the HIP runtime reports a non-negative function attribute")
                    })
            };
            let max_threads = attribute(MAX_THREADS_PER_BLOCK)?;
            let static_shared = attribute(SHARED_SIZE_BYTES)?;
            let statistic = |name: &str, description: &str, value| ProgramStatistic {
                name: name.into(),
                description: description.into(),
                value: StatisticValue::Uint(value),
            };
            let statistics = vec![
                statistic(
                    "registers",
                    "HIP_FUNC_ATTRIBUTE_NUM_REGS: VGPRs of one lane",
                    attribute(NUM_REGS)?,
                ),
                statistic(
                    "local bytes",
                    "HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES: scratch bytes of one lane",
                    attribute(LOCAL_SIZE_BYTES)?,
                ),
                statistic(
                    "static shared bytes",
                    "HIP_FUNC_ATTRIBUTE_SHARED_SIZE_BYTES: static LDS bytes of one workgroup",
                    static_shared,
                ),
                statistic(
                    "max threads per block",
                    "HIP_FUNC_ATTRIBUTE_MAX_THREADS_PER_BLOCK: maximum threads per workgroup",
                    max_threads,
                ),
            ];
            functions.push(DirectFunction {
                raw,
                max_threads,
                static_shared,
                statistics,
                dynamic_shared_limit: AtomicU64::new(attribute(MAX_DYNAMIC_SHARED_SIZE_BYTES)?),
                dynamic_shared_raise: Mutex::new(()),
            });
        }
        Ok(Self {
            module: Arc::new(module),
            functions,
            image_bytes: u64::try_from(image.len()).expect("an HSACO's size fits u64"),
            edge: driver::Edge::Complete,
        })
    }

    pub(crate) fn context(&self) -> &Arc<driver::Context> {
        &self.module.context
    }

    pub(crate) fn function(&self, function: usize) -> Handle {
        self.functions[function].raw
    }

    pub fn image_bytes(&self) -> u64 {
        self.image_bytes
    }

    pub fn max_threads_per_block(&self, function: usize) -> u64 {
        self.functions[function].max_threads
    }

    pub fn static_shared_bytes(&self, function: usize) -> u64 {
        self.functions[function].static_shared
    }

    pub fn statistics(&self, function: usize) -> &[ProgramStatistic] {
        &self.functions[function].statistics
    }

    pub fn active_blocks(
        &self,
        device: &Device,
        function: usize,
        threads: u64,
        shared_bytes: u64,
    ) -> Result<u64, ExecutionError> {
        let function = &self.functions[function];
        function.admit_shared(device, shared_bytes)?;
        let threads = u32::try_from(threads).map_err(|_| {
            ExecutionError::SubmissionFailed("native block size exceeds driver ABI".into())
        })?;
        driver::occupancy_max_active_blocks(device.context(), function.raw, threads, shared_bytes)
            .map(u64::from)
            .map_err(submission)
    }
}

impl DirectFunction {
    fn admit_shared(&self, device: &Device, bytes: u64) -> Result<(), ExecutionError> {
        if bytes <= self.dynamic_shared_limit.load(Ordering::Acquire) {
            return Ok(());
        }
        let _guard = self
            .dynamic_shared_raise
            .lock()
            .expect("dynamic shared limit lock is never poisoned");
        if bytes <= self.dynamic_shared_limit.load(Ordering::Acquire) {
            return Ok(());
        }
        let value = i32::try_from(bytes).map_err(|_| {
            ExecutionError::SubmissionFailed("dynamic shared size exceeds driver ABI".into())
        })?;
        driver::set_function_attribute(
            device.context(),
            self.raw,
            MAX_DYNAMIC_SHARED_SIZE_BYTES,
            value,
        )
        .map_err(submission)?;
        self.dynamic_shared_limit.fetch_max(bytes, Ordering::AcqRel);
        Ok(())
    }
}

pub struct DirectLaunch<'a> {
    pub module: &'a DirectModule,
    pub function: usize,
    pub buffers: &'a [(&'a Buffer, u64)],
    pub words: &'a [u8],
    pub scalar_results: Option<(&'a Buffer, u64)>,
    pub grid: [u64; 3],
    pub block: [u64; 3],
    pub shared_bytes: u64,
}

impl DirectLaunch<'_> {
    pub fn is_empty(&self) -> bool {
        self.grid.contains(&0) || self.block.contains(&0)
    }
}

static NEXT_HOST_WORD_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_STAMPS_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_DAG_BUILDER_ID: AtomicU64 = AtomicU64::new(1);

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct DagToken {
    builder_id: u64,
    id: driver::DagNodeId,
}

static QUARANTINED_EXECS: Mutex<Vec<Arc<GraphExecOwner>>> = Mutex::new(Vec::new());

fn quarantine_execs(execs: Vec<Arc<GraphExecOwner>>) {
    if execs.is_empty() {
        return;
    }
    let mut q = QUARANTINED_EXECS
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    q.extend(execs);
}

#[derive(Clone, PartialEq, Eq)]
struct FormedLaunch {
    function: Handle,
    grid: [u32; 3],
    block: [u32; 3],
    shared_bytes: u32,
    buffer_ids: Vec<u64>,
    buffers: Vec<u64>,
    scalar_result_id: u64,
    scalar_results: u64,
    words: Vec<u8>,
    edge: driver::Edge,
}

unsafe impl Send for FormedLaunch {}
unsafe impl Sync for FormedLaunch {}

impl FormedLaunch {
    fn form(
        device: &Device,
        launch: &DirectLaunch<'_>,
        enabled: bool,
    ) -> Result<Self, ExecutionError> {
        let function = &launch.module.functions[launch.function];
        let grid = match enabled {
            true => launch.grid,
            false => launch.grid.map(|blocks| blocks.max(1)),
        };
        let block = match enabled {
            true => launch.block,
            false => launch.block.map(|threads| threads.max(1)),
        };
        let words_bytes = if launch.words.is_empty() {
            8u64
        } else {
            launch.words.len() as u64
        };
        let param_bytes = (launch.buffers.len() as u64)
            .checked_add(1)
            .and_then(|pointers| pointers.checked_mul(8))
            .and_then(|pointer_bytes| pointer_bytes.checked_add(words_bytes))
            .ok_or_else(|| {
                ExecutionError::SubmissionFailed("native launch parameter size overflowed".into())
            })?;
        let ValidatedLaunch::Active {
            grid: Some(grid),
            group: Some(block),
        } = device
            .launch_contract(function.max_threads)
            .validate(&DirectLaunchRequest {
                buffer_slots: 0,
                grid: LaunchGrid::Direct(grid),
                group: Some(block),
                static_shared_bytes: function.static_shared,
                dynamic_shared_bytes: launch.shared_bytes,
                param_bytes,
            })?
        else {
            return Err(ExecutionError::SubmissionFailed(
                "native launch has an empty grid or block".into(),
            ));
        };
        function.admit_shared(device, launch.shared_bytes)?;
        let buffer_ids = launch
            .buffers
            .iter()
            .map(|(buffer, _)| buffer.identity())
            .collect();
        let buffers = launch
            .buffers
            .iter()
            .map(|(buffer, offset)| buffer.pointer() + offset)
            .collect();
        let scalar_result_id = launch
            .scalar_results
            .map_or(0, |(buffer, _)| buffer.identity());
        let scalar_results = launch
            .scalar_results
            .map_or(0, |(buffer, offset)| buffer.pointer() + offset);
        let words = if launch.words.is_empty() {
            vec![0; 8]
        } else {
            launch.words.to_vec()
        };
        let shared_bytes = u32::try_from(launch.shared_bytes).map_err(|_| {
            ExecutionError::SubmissionFailed("native launch geometry exceeds driver ABI".into())
        })?;
        Ok(Self {
            function: function.raw,
            grid,
            block,
            shared_bytes,
            buffer_ids,
            buffers,
            scalar_result_id,
            scalar_results,
            words,
            edge: launch.module.edge,
        })
    }

    fn node(&self, parameters: &mut [*mut c_void]) -> driver::KernelNodeParams {
        driver::KernelNodeParams {
            block: self.block,
            extra: std::ptr::null_mut(),
            function: self.function,
            grid: self.grid,
            parameters: parameters.as_mut_ptr(),
            shared_bytes: self.shared_bytes,
        }
    }

    fn parameters(&mut self) -> Vec<*mut c_void> {
        let mut parameters: Vec<*mut c_void> = Vec::with_capacity(self.buffers.len() + 2);
        parameters.extend(
            self.buffers
                .iter_mut()
                .map(|pointer| (pointer as *mut u64).cast::<c_void>()),
        );
        parameters.push(self.words.as_mut_ptr().cast());
        parameters.push((&mut self.scalar_results as *mut u64).cast());
        parameters
    }
}

struct GraphNode {
    placeholder: FormedLaunch,
    launch: FormedLaunch,
    enabled: bool,
}

struct GraphMarks {
    rest: Arc<Event>,
    sampled: Vec<Arc<Event>>,
}

impl GraphMarks {
    fn new(rest: Arc<Event>) -> Self {
        Self {
            rest,
            sampled: Vec::new(),
        }
    }
}

#[derive(Clone)]
pub struct DirectExternalOp {
    inner: DirectExternalOpInner,
}

#[derive(Clone)]
enum DirectExternalOpInner {
    BatchMemOp(Vec<(BatchOpKind, u64, u32)>),
    Kernel {
        function: PeerFunction,
        _owner: Arc<dyn std::any::Any + Send + Sync>,
        grid: [u32; 3],
        block: [u32; 3],
        shared_bytes: u32,
        param_bytes: Vec<u8>,
        param_offsets: Vec<usize>,
        host_gated: bool,
    },
    MemcpyDtoH {
        dst_host: usize,
        src_dev: u64,
        bytes: usize,
    },
    MemcpyHtoD {
        dst_dev: u64,
        src_host: usize,
        bytes: usize,
    },
}

impl std::fmt::Debug for DirectExternalOp {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match &self.inner {
            DirectExternalOpInner::BatchMemOp(ops) => {
                f.debug_tuple("DirectExternalOp::BatchMemOp").field(ops).finish()
            }
            DirectExternalOpInner::Kernel {
                function,
                grid,
                block,
                shared_bytes,
                param_bytes,
                param_offsets,
                ..
            } => f
                .debug_struct("DirectExternalOp::Kernel")
                .field("function", function)
                .field("grid", grid)
                .field("block", block)
                .field("shared_bytes", shared_bytes)
                .field("param_bytes_len", &param_bytes.len())
                .field("param_offsets", param_offsets)
                .finish(),
            DirectExternalOpInner::MemcpyDtoH {
                dst_host,
                src_dev,
                bytes,
            } => f
                .debug_struct("DirectExternalOp::MemcpyDtoH")
                .field("dst_host", dst_host)
                .field("src_dev", src_dev)
                .field("bytes", bytes)
                .finish(),
            DirectExternalOpInner::MemcpyHtoD {
                dst_dev,
                src_host,
                bytes,
            } => f
                .debug_struct("DirectExternalOp::MemcpyHtoD")
                .field("dst_dev", dst_dev)
                .field("src_host", src_host)
                .field("bytes", bytes)
                .finish(),
        }
    }
}

impl PartialEq for DirectExternalOp {
    fn eq(&self, other: &Self) -> bool {
        match (&self.inner, &other.inner) {
            (DirectExternalOpInner::BatchMemOp(a), DirectExternalOpInner::BatchMemOp(b)) => a == b,
            (
                DirectExternalOpInner::Kernel {
                    function: fa,
                    grid: ga,
                    block: ba,
                    shared_bytes: sa,
                    param_bytes: pba,
                    param_offsets: poa,
                    ..
                },
                DirectExternalOpInner::Kernel {
                    function: fb,
                    grid: gb,
                    block: bb,
                    shared_bytes: sb,
                    param_bytes: pbb,
                    param_offsets: pob,
                    ..
                },
            ) => fa == fb && ga == gb && ba == bb && sa == sb && pba == pbb && poa == pob,
            (
                DirectExternalOpInner::MemcpyDtoH {
                    dst_host: da,
                    src_dev: sa,
                    bytes: ba,
                },
                DirectExternalOpInner::MemcpyDtoH {
                    dst_host: db,
                    src_dev: sb,
                    bytes: bb,
                },
            ) => da == db && sa == sb && ba == bb,
            (
                DirectExternalOpInner::MemcpyHtoD {
                    dst_dev: da,
                    src_host: sa,
                    bytes: ba,
                },
                DirectExternalOpInner::MemcpyHtoD {
                    dst_dev: db,
                    src_host: sb,
                    bytes: bb,
                },
            ) => da == db && sa == sb && ba == bb,
            _ => false,
        }
    }
}

impl Eq for DirectExternalOp {}

impl DirectExternalOp {
    /// # Safety
    /// Every `(kind, addr, val)` must name a valid 4-byte-aligned address.
    pub unsafe fn batch_mem_op(ops: Vec<(BatchOpKind, u64, u32)>) -> Self {
        Self {
            inner: DirectExternalOpInner::BatchMemOp(ops),
        }
    }

    /// # Safety
    /// Caller must uphold valid function, owner, ABI layout, and lifetimes.
    pub unsafe fn kernel(
        function: PeerFunction,
        owner: Arc<dyn std::any::Any + Send + Sync>,
        grid: [u32; 3],
        block: [u32; 3],
        shared_bytes: u32,
        param_bytes: Vec<u8>,
        param_offsets: Vec<usize>,
    ) -> Self {
        Self {
            inner: DirectExternalOpInner::Kernel {
                function,
                _owner: owner,
                grid,
                block,
                shared_bytes,
                param_bytes,
                param_offsets,
                host_gated: false,
            },
        }
    }

    /// # Safety
    /// Same safety contract as [`Self::kernel`].
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn host_gated_kernel(
        function: PeerFunction,
        owner: Arc<dyn std::any::Any + Send + Sync>,
        grid: [u32; 3],
        block: [u32; 3],
        shared_bytes: u32,
        param_bytes: Vec<u8>,
        param_offsets: Vec<usize>,
    ) -> Self {
        Self {
            inner: DirectExternalOpInner::Kernel {
                function,
                _owner: owner,
                grid,
                block,
                shared_bytes,
                param_bytes,
                param_offsets,
                host_gated: true,
            },
        }
    }

    /// # Safety
    /// `dst_host` and `src_dev` must be valid for `bytes` until GPU completion.
    pub unsafe fn memcpy_dtoh(dst_host: *mut u8, src_dev: u64, bytes: usize) -> Self {
        Self {
            inner: DirectExternalOpInner::MemcpyDtoH {
                dst_host: dst_host as usize,
                src_dev,
                bytes,
            },
        }
    }

    /// # Safety
    /// `dst_dev` and `src_host` must be valid for `bytes` until GPU completion.
    pub unsafe fn memcpy_htod(dst_dev: u64, src_host: *const u8, bytes: usize) -> Self {
        Self {
            inner: DirectExternalOpInner::MemcpyHtoD {
                dst_dev,
                src_host: src_host as usize,
                bytes,
            },
        }
    }

    pub fn is_host_gated(&self) -> bool {
        match &self.inner {
            DirectExternalOpInner::BatchMemOp(ops) => {
                ops.iter().any(|&(kind, _, _)| kind.is_wait())
            }
            DirectExternalOpInner::Kernel { host_gated, .. } => *host_gated,
            DirectExternalOpInner::MemcpyDtoH { .. }
            | DirectExternalOpInner::MemcpyHtoD { .. } => false,
        }
    }

    pub fn as_batch_mem_ops(&self) -> Option<&[(BatchOpKind, u64, u32)]> {
        match &self.inner {
            DirectExternalOpInner::BatchMemOp(ops) => Some(ops.as_slice()),
            _ => None,
        }
    }

    /// # Safety
    /// `ctx` and `stream` must match the op's context and all pointers must outlive completion.
    pub unsafe fn launch_on_peer_stream(
        &self,
        ctx: &crate::peer::PeerContext,
        stream: &crate::peer::PeerStream,
    ) -> Result<(), crate::peer::DriverError> {
        match &self.inner {
            DirectExternalOpInner::BatchMemOp(ops) => {
                if ops.is_empty() {
                    return Ok(());
                }
                ctx.stream_batch_mem_op(stream, ops)
            }
            DirectExternalOpInner::Kernel {
                function,
                grid,
                block,
                shared_bytes,
                param_bytes,
                param_offsets,
                ..
            } => {
                let mut params: Vec<*mut c_void> = param_offsets
                    .iter()
                    .map(|&off| unsafe { param_bytes.as_ptr().add(off) as *mut c_void })
                    .collect();
                unsafe {
                    ctx.launch_kernel(
                        function,
                        *grid,
                        *block,
                        *shared_bytes,
                        stream,
                        &mut params,
                    )
                }
            }
            DirectExternalOpInner::MemcpyDtoH {
                dst_host,
                src_dev,
                bytes,
            } => unsafe { ctx.memcpy_dtoh_async(*dst_host as *mut u8, *src_dev, *bytes, stream) },
            DirectExternalOpInner::MemcpyHtoD {
                dst_dev,
                src_host,
                bytes,
            } => unsafe { ctx.memcpy_htod_async(*dst_dev, *src_host as *const u8, *bytes, stream) },
        }
    }

    /// # Safety
    /// Same safety requirements as [`Self::launch_on_peer_stream`].
    pub unsafe fn add_to_peer_graph(
        &self,
        graph: &mut crate::peer::PeerGraph,
    ) -> Result<(), crate::peer::DriverError> {
        match &self.inner {
            DirectExternalOpInner::BatchMemOp(ops) => {
                if !ops.is_empty() {
                    graph.add_batch_mem_op_node(ops)?;
                }
                Ok(())
            }
            DirectExternalOpInner::Kernel {
                function,
                grid,
                block,
                shared_bytes,
                param_bytes,
                param_offsets,
                ..
            } => {
                let mut params: Vec<*mut c_void> = param_offsets
                    .iter()
                    .map(|&off| unsafe { param_bytes.as_ptr().add(off) as *mut c_void })
                    .collect();
                unsafe {
                    graph.add_kernel_node(function, *grid, *block, *shared_bytes, &mut params)?;
                }
                Ok(())
            }
            DirectExternalOpInner::MemcpyDtoH {
                dst_host,
                src_dev,
                bytes,
            } => {
                if *bytes > 0 {
                    unsafe {
                        graph.add_memcpy_dtoh_node(*dst_host as *mut u8, *src_dev, *bytes)?;
                    }
                }
                Ok(())
            }
            DirectExternalOpInner::MemcpyHtoD {
                dst_dev,
                src_host,
                bytes,
            } => {
                if *bytes > 0 {
                    unsafe {
                        graph.add_memcpy_htod_node(*dst_dev, *src_host as *const u8, *bytes)?;
                    }
                }
                Ok(())
            }
        }
    }

    pub fn structure_key(&self) -> (u64, u64) {
        match &self.inner {
            DirectExternalOpInner::BatchMemOp(ops) => (1, ops.len() as u64),
            DirectExternalOpInner::Kernel { param_offsets, .. } => (2, param_offsets.len() as u64),
            DirectExternalOpInner::MemcpyDtoH { .. } => (3, 1),
            DirectExternalOpInner::MemcpyHtoD { .. } => (4, 1),
        }
    }

    pub fn is_batch_mem_op(&self) -> bool {
        matches!(self.inner, DirectExternalOpInner::BatchMemOp(_))
    }

    pub fn encode_split_binding_words(
        &self,
        launch_into: &mut Vec<u64>,
        word_into: &mut Vec<u64>,
    ) {
        match &self.inner {
            DirectExternalOpInner::BatchMemOp(ops) => {
                launch_into.push(1);
                launch_into.push(ops.len() as u64);
                for &(kind, addr, val) in ops {
                    word_into.push(kind.tag());
                    word_into.push(addr);
                    word_into.push(u64::from(val));
                }
            }
            _ => self.encode_binding_words(launch_into),
        }
    }

    pub fn encode_binding_words(&self, into: &mut Vec<u64>) {
        match &self.inner {
            DirectExternalOpInner::BatchMemOp(ops) => {
                into.push(1);
                into.push(ops.len() as u64);
                for &(kind, addr, val) in ops {
                    into.push(kind.tag());
                    into.push(addr);
                    into.push(u64::from(val));
                }
            }
            DirectExternalOpInner::Kernel {
                function,
                grid,
                block,
                shared_bytes,
                param_bytes,
                param_offsets,
                ..
            } => {
                into.push(2);
                into.push(function.raw() as usize as u64);
                into.push((u64::from(grid[0]) << 32) | u64::from(grid[1]));
                into.push((u64::from(grid[2]) << 32) | u64::from(block[0]));
                into.push((u64::from(block[1]) << 32) | u64::from(block[2]));
                into.push((u64::from(*shared_bytes) << 32) | (param_bytes.len() as u64));
                for &off in param_offsets {
                    into.push(off as u64);
                }
                for chunk in param_bytes.chunks(8) {
                    let mut word = [0u8; 8];
                    word[..chunk.len()].copy_from_slice(chunk);
                    into.push(u64::from_le_bytes(word));
                }
            }
            DirectExternalOpInner::MemcpyDtoH {
                dst_host,
                src_dev,
                bytes,
            } => {
                into.push(3);
                into.push(*dst_host as u64);
                into.push(*src_dev);
                into.push(*bytes as u64);
            }
            DirectExternalOpInner::MemcpyHtoD {
                dst_dev,
                src_host,
                bytes,
            } => {
                into.push(4);
                into.push(*dst_dev);
                into.push(*src_host as u64);
                into.push(*bytes as u64);
            }
        }
    }

    fn with_kernel_params<R>(
        function: PeerFunction,
        grid: [u32; 3],
        block: [u32; 3],
        shared_bytes: u32,
        param_bytes: &[u8],
        param_offsets: &[usize],
        f: impl FnOnce(&driver::KernelNodeParams) -> Result<R, driver::DriverError>,
    ) -> Result<Result<R, driver::DriverError>, ExecutionError> {
        let mut params = Self::kernel_param_ptrs(param_bytes, param_offsets)?;
        let node_params = driver::KernelNodeParams {
            block,
            extra: std::ptr::null_mut(),
            function: function.raw(),
            grid,
            parameters: params.as_mut_ptr(),
            shared_bytes,
        };
        Ok(f(&node_params))
    }

    fn kernel_param_ptrs(
        param_bytes: &[u8],
        param_offsets: &[usize],
    ) -> Result<Vec<*mut c_void>, ExecutionError> {
        let base = param_bytes.as_ptr() as *mut u8;
        let mut ptrs = Vec::with_capacity(param_offsets.len());
        for &off in param_offsets {
            if off >= param_bytes.len() {
                return Err(ExecutionError::SubmissionFailed(format!(
                    "external kernel param offset {off} out of bounds for {} bytes",
                    param_bytes.len()
                )));
            }
            ptrs.push(unsafe { base.add(off).cast::<c_void>() });
        }
        Ok(ptrs)
    }
}

#[derive(PartialEq, Eq)]
struct UploadNode {
    placeholder_dst: u64,
    placeholder_src: usize,
    dst_id: u64,
    dst_device: u64,
    src_id: u64,
    src_host: usize,
    bytes: usize,
    enabled: bool,
}

pub struct DirectGraphBuilder {
    builder_id: u64,
    device: Device,
    graph: driver::Graph,
    uploads: Vec<UploadNode>,
    nodes: Vec<GraphNode>,
    rest: Option<Arc<Event>>,
    words: Vec<WordNode>,
    external_ops: Vec<DirectExternalOp>,
    retained_owners: Vec<Arc<dyn std::any::Any + Send + Sync>>,
    host_gated: bool,
    launches: GraphCensus,
}

struct WordNode {
    id: u64,
    address: u64,
    value: u32,
    kind: WordKind,
}

enum WordKind {
    Wait,
    Write,
}

impl WordKind {
    fn operation(&self) -> driver::WordOperation {
        match self {
            Self::Wait => driver::WordOperation::Wait,
            Self::Write => driver::WordOperation::Write,
        }
    }
}

impl DirectGraphBuilder {
    pub fn new(device: &Device) -> Result<Self, ExecutionError> {
        Ok(Self {
            builder_id: NEXT_DAG_BUILDER_ID.fetch_add(1, Ordering::Relaxed),
            device: device.clone(),
            graph: driver::Graph::new(device.context()).map_err(submission)?,
            uploads: Vec::new(),
            nodes: Vec::new(),
            rest: None,
            words: Vec::new(),
            external_ops: Vec::new(),
            retained_owners: Vec::new(),
            host_gated: false,
            launches: GraphCensus::default(),
        })
    }

    fn resolve_deps(&self, deps: &[DagToken]) -> Result<Vec<driver::DagNodeId>, ExecutionError> {
        let mut ids = Vec::with_capacity(deps.len());
        for &tok in deps {
            if tok.builder_id != self.builder_id {
                return Err(ExecutionError::SubmissionFailed(
                    "DAG dependency token belongs to a different HIP graph builder".into(),
                ));
            }
            if !ids.contains(&tok.id) {
                ids.push(tok.id);
            }
        }
        Ok(ids)
    }

    fn retain_owner(&mut self, owner: &Arc<dyn std::any::Any + Send + Sync>) {
        if !self.retained_owners.iter().any(|o| Arc::ptr_eq(o, owner)) {
            self.retained_owners.push(Arc::clone(owner));
        }
    }

    pub fn upload(
        &mut self,
        dst_device: u64,
        src_host: *const u8,
        bytes: u64,
    ) -> Result<(), ExecutionError> {
        let count = usize::try_from(bytes).map_err(|_| {
            ExecutionError::SubmissionFailed(
                "a graph upload mirror exceeds the host's address space".into(),
            )
        })?;
        assert!(
            count > 0,
            "a graph upload mirror placeholder must copy at least one byte"
        );
        self.graph
            .push_upload(dst_device, src_host, count)
            .map_err(|error| self.driver_error(0, error))?;
        self.uploads.push(UploadNode {
            placeholder_dst: dst_device,
            placeholder_src: src_host as usize,
            dst_id: 0,
            dst_device,
            src_id: 0,
            src_host: src_host as usize,
            bytes: count,
            enabled: true,
        });
        self.count_launch()
    }

    pub fn upload_deps(
        &mut self,
        dst_device: u64,
        src_host: *const u8,
        bytes: u64,
        deps: &[DagToken],
    ) -> Result<DagToken, ExecutionError> {
        let dep_ids = self.resolve_deps(deps)?;
        let count = usize::try_from(bytes).map_err(|_| {
            ExecutionError::SubmissionFailed(
                "a graph upload mirror exceeds the host's address space".into(),
            )
        })?;
        assert!(
            count > 0,
            "a graph upload mirror placeholder must copy at least one byte"
        );
        let id = self
            .graph
            .push_upload_deps(dst_device, src_host, count, &dep_ids)
            .map_err(|error| self.driver_error(0, error))?;
        self.uploads.push(UploadNode {
            placeholder_dst: dst_device,
            placeholder_src: src_host as usize,
            dst_id: 0,
            dst_device,
            src_id: 0,
            src_host: src_host as usize,
            bytes: count,
            enabled: true,
        });
        self.count_launch()?;
        Ok(DagToken {
            builder_id: self.builder_id,
            id,
        })
    }

    pub fn push_memcpy_dtoh(
        &mut self,
        dst_host: *mut u8,
        src_dev: u64,
        bytes: usize,
        deps: &[DagToken],
    ) -> Result<DagToken, ExecutionError> {
        let dep_ids = self.resolve_deps(deps)?;
        let id = self
            .graph
            .push_memcpy_dtoh_deps(dst_host, src_dev, bytes, &dep_ids)
            .map_err(|error| self.driver_error(0, error))?;
        self.count_launch()?;
        Ok(DagToken {
            builder_id: self.builder_id,
            id,
        })
    }

    pub fn push_memcpy_htod(
        &mut self,
        dst_dev: u64,
        src_host: *const u8,
        bytes: usize,
        deps: &[DagToken],
    ) -> Result<DagToken, ExecutionError> {
        let dep_ids = self.resolve_deps(deps)?;
        let id = self
            .graph
            .push_memcpy_htod_deps(dst_dev, src_host, bytes, &dep_ids)
            .map_err(|error| self.driver_error(0, error))?;
        self.count_launch()?;
        Ok(DagToken {
            builder_id: self.builder_id,
            id,
        })
    }

    pub fn push_batch_mem_op_deps(
        &mut self,
        ops: &[(BatchOpKind, u64, u32)],
        deps: &[DagToken],
    ) -> Result<DagToken, ExecutionError> {
        let dep_ids = self.resolve_deps(deps)?;
        let raw_ops: Vec<driver::StreamMemOp> = ops
            .iter()
            .map(|&(kind, addr, val)| kind.to_raw(addr, val))
            .collect();
        if ops.iter().any(|&(kind, _, _)| kind.is_wait()) {
            self.mark_host_gated();
        }
        let id = self
            .graph
            .push_batch_mem_ops_deps(&raw_ops, &dep_ids)
            .map_err(|error| self.driver_error(0, error))?;
        self.count_launch()?;
        Ok(DagToken {
            builder_id: self.builder_id,
            id,
        })
    }

    pub fn push_kernel_deps(
        &mut self,
        op: &DirectExternalOp,
        deps: &[DagToken],
    ) -> Result<DagToken, ExecutionError> {
        let DirectExternalOpInner::Kernel {
            function,
            _owner,
            grid,
            block,
            shared_bytes,
            param_bytes,
            param_offsets,
            host_gated,
        } = &op.inner
        else {
            return Err(ExecutionError::SubmissionFailed(
                "push_kernel_deps requires a Kernel DirectExternalOp".into(),
            ));
        };
        let dep_ids = self.resolve_deps(deps)?;
        if *host_gated {
            self.mark_host_gated();
        }
        let id = DirectExternalOp::with_kernel_params(
            *function,
            *grid,
            *block,
            *shared_bytes,
            param_bytes,
            param_offsets,
            |node_params| self.graph.push_raw_kernel_deps(node_params, &dep_ids),
        )?
        .map_err(|error| self.driver_error(0, error))?;
        self.retain_owner(_owner);
        self.count_launch()?;
        Ok(DagToken {
            builder_id: self.builder_id,
            id,
        })
    }

    pub fn external_op(&mut self, op: DirectExternalOp) -> Result<(), ExecutionError> {
        match &op.inner {
            DirectExternalOpInner::BatchMemOp(ops) => {
                let raw_ops: Vec<driver::StreamMemOp> = ops
                    .iter()
                    .map(|&(kind, addr, val)| kind.to_raw(addr, val))
                    .collect();
                let has_wait = ops.iter().any(|&(kind, _, _)| kind.is_wait());
                if has_wait {
                    self.host_gated = true;
                }
                self.graph
                    .push_batch_mem_ops(&raw_ops, has_wait)
                    .map_err(|error| self.driver_error(0, error))?;
            }
            DirectExternalOpInner::Kernel {
                function,
                _owner,
                grid,
                block,
                shared_bytes,
                param_bytes,
                param_offsets,
                host_gated,
            } => {
                if *host_gated {
                    self.host_gated = true;
                }
                DirectExternalOp::with_kernel_params(
                    *function,
                    *grid,
                    *block,
                    *shared_bytes,
                    param_bytes,
                    param_offsets,
                    |node_params| self.graph.push_raw_kernel(node_params, *host_gated).map(|_| ()),
                )?
                .map_err(|error| self.driver_error(0, error))?;
                self.retain_owner(_owner);
            }
            DirectExternalOpInner::MemcpyDtoH {
                dst_host,
                src_dev,
                bytes,
            } => {
                let params =
                    driver::Memcpy1DParams::device_to_host(*dst_host as *mut u8, *src_dev, *bytes);
                self.graph
                    .push_external_memcpy(&params)
                    .map_err(|error| self.driver_error(0, error))?;
            }
            DirectExternalOpInner::MemcpyHtoD {
                dst_dev,
                src_host,
                bytes,
            } => {
                let params =
                    driver::Memcpy1DParams::host_to_device(*dst_dev, *src_host as *const u8, *bytes);
                self.graph
                    .push_external_memcpy(&params)
                    .map_err(|error| self.driver_error(0, error))?;
            }
        }
        self.external_ops.push(op);
        self.count_launch()
    }

    fn count_launch(&mut self) -> Result<(), ExecutionError> {
        self.launches = self.launches.plus(GraphCensus::launch(0)).ok_or_else(|| {
            ExecutionError::SubmissionFailed("a graph's launch census overflows".into())
        })?;
        Ok(())
    }

    pub fn mark_host_gated(&mut self) {
        self.host_gated = true;
        self.graph.mark_wait_barrier();
    }

    pub fn wait_word(&mut self, word: &HostWord, value: u32) -> Result<(), ExecutionError> {
        self.host_gated = true;
        self.push_word(word, value, WordKind::Wait)
    }

    fn driver_error(&self, required: u64, error: driver::DriverError) -> ExecutionError {
        graph_driver_error(required, || self.device.refusal_reading(), error)
    }

    pub fn write_word(&mut self, word: &HostWord, value: u32) -> Result<(), ExecutionError> {
        self.push_word(word, value, WordKind::Write)
    }

    fn push_word(
        &mut self,
        word: &HostWord,
        value: u32,
        kind: WordKind,
    ) -> Result<(), ExecutionError> {
        let id = word.identity();
        let address = word.device_address();
        self.graph
            .push_word(kind.operation(), address, value)
            .map_err(|error| self.driver_error(0, error))?;
        self.count_launch()?;
        self.words.push(WordNode {
            id,
            address,
            value,
            kind,
        });
        Ok(())
    }

    pub fn mark(&mut self) -> Result<(), ExecutionError> {
        let rest = match &self.rest {
            Some(rest) => rest.clone(),
            None => Arc::new(
                Event::stamp(self.device.context())
                    .map_err(|error| self.driver_error(0, error))?,
            ),
        };
        self.graph
            .push_mark(&rest)
            .map_err(|error| self.driver_error(0, error))?;
        self.rest = Some(rest);
        self.count_launch()
    }

    pub fn launch(
        &mut self,
        launch: &DirectLaunch<'_>,
        after: &[usize],
        enabled: bool,
    ) -> Result<(), ExecutionError> {
        let mut formed = FormedLaunch::form(&self.device, launch, enabled)?;
        let mut parameters = formed.parameters();
        let node = formed.node(&mut parameters);
        self.graph
            .push_kernel(&node, formed.edge, after)
            .map_err(|error| self.driver_error(0, error))?;
        self.nodes.push(GraphNode {
            placeholder: formed.clone(),
            launch: formed,
            enabled,
        });
        self.count_launch()
    }

    pub fn launch_deps(
        &mut self,
        launch: &DirectLaunch<'_>,
        after: &[usize],
        external_deps: &[DagToken],
        allow_programmatic: bool,
        enabled: bool,
    ) -> Result<(usize, DagToken), ExecutionError> {
        let dep_ids = self.resolve_deps(external_deps)?;
        let mut formed = FormedLaunch::form(&self.device, launch, enabled)?;
        let mut parameters = formed.parameters();
        let node = formed.node(&mut parameters);
        let id = self
            .graph
            .push_kernel_deps(&node, formed.edge, after, &dep_ids, allow_programmatic)
            .map_err(|error| self.driver_error(0, error))?;
        let index = self.nodes.len();
        self.nodes.push(GraphNode {
            placeholder: formed.clone(),
            launch: formed,
            enabled,
        });
        self.count_launch()?;
        Ok((
            index,
            DagToken {
                builder_id: self.builder_id,
                id,
            },
        ))
    }

    pub fn instantiate(self) -> Result<DirectGraph, ExecutionError> {
        let census = GraphCensus::graph(self.launches).ok_or_else(|| {
            ExecutionError::SubmissionFailed("a graph's census overflows".into())
        })?;
        let required = crate::graph_cost::census_bytes(&self.device, census);
        let refused = |error: driver::DriverError| self.driver_error(required, error);
        let change = self.device.graphs().entry().change();
        let exec = self.graph.instantiate().map_err(refused)?;
        for (index, node) in self.nodes.iter().enumerate() {
            if !node.enabled {
                exec.set_enabled(self.graph.node(index), false)
                    .map_err(refused)?;
            }
        }
        exec.upload(self.device.stream()).map_err(refused)?;
        self.device.stream().synchronize().map_err(refused)?;
        self.device.stream().synchronize_direct().map_err(refused)?;
        let launched = Event::sync_only(self.device.context()).map_err(refused)?;
        self.device.graphs().instantiated(&change, census)?;
        let exec = Arc::new(GraphExecOwner {
            exec: Some(exec),
            census,
            device: self.device.clone(),
            _retained_owners: self.retained_owners,
        });
        Ok(DirectGraph {
            exec,
            launched,
            marks: self.rest.map(GraphMarks::new),
            graph: self.graph,
            uploads: self.uploads,
            nodes: self.nodes,
            words: self.words,
            external_ops: self.external_ops,
            host_gated: self.host_gated,
            census,
        })
    }
}

struct GraphExecOwner {
    exec: Option<driver::GraphExec>,
    census: GraphCensus,
    device: Device,
    _retained_owners: Vec<Arc<dyn std::any::Any + Send + Sync>>,
}

impl GraphExecOwner {
    fn raw(&self) -> &driver::GraphExec {
        self.exec
            .as_ref()
            .expect("GraphExecOwner::exec is present until drop")
    }
}

impl Drop for GraphExecOwner {
    fn drop(&mut self) {
        drop(self.exec.take());
        self.device.graphs().dropped(self.census);
    }
}

pub struct DirectGraph {
    exec: Arc<GraphExecOwner>,
    launched: Event,
    marks: Option<GraphMarks>,
    graph: driver::Graph,
    uploads: Vec<UploadNode>,
    nodes: Vec<GraphNode>,
    words: Vec<WordNode>,
    external_ops: Vec<DirectExternalOp>,
    host_gated: bool,
    census: GraphCensus,
}

impl DirectGraph {
    pub fn is_host_gated(&self) -> bool {
        self.host_gated
    }

    pub fn census(&self) -> GraphCensus {
        self.census
    }

    pub fn nodes(&self) -> usize {
        self.nodes.len()
    }

    pub fn words(&self) -> usize {
        self.words.len()
    }

    pub fn bind_word(
        &mut self,
        index: usize,
        word: &HostWord,
        value: u32,
    ) -> Result<(), ExecutionError> {
        let node = &mut self.words[index];
        let id = word.identity();
        let address = word.device_address();
        if (node.id, node.address, node.value) != (id, address, value) {
            self.exec
                .raw()
                .set_word(
                    self.graph.word(index),
                    node.kind.operation(),
                    address,
                    value,
                )
                .map_err(submission)?;
            (node.id, node.address, node.value) = (id, address, value);
        }
        Ok(())
    }

    pub fn sample(&mut self, marks: &[(&Stamps, usize)]) -> Result<(), ExecutionError> {
        let Some(state) = &mut self.marks else {
            assert!(marks.is_empty(), "DirectGraph::sample: graph has no marks");
            return Ok(());
        };
        if marks.is_empty() && state.sampled.is_empty() {
            return Ok(());
        }
        for (node, (stamps, mark)) in marks.iter().enumerate() {
            let event = stamps.events[*mark].clone();
            self.exec
                .raw()
                .set_event(self.graph.mark(node), &event)
                .map_err(submission)?;
            if node < state.sampled.len() {
                state.sampled[node] = event;
            } else {
                state.sampled.push(event);
            }
        }
        while state.sampled.len() > marks.len() {
            let node = state.sampled.len() - 1;
            self.exec
                .raw()
                .set_event(self.graph.mark(node), &state.rest)
                .map_err(submission)?;
            state.sampled.pop();
        }
        Ok(())
    }

    pub fn idle(&self) -> Result<bool, ExecutionError> {
        self.launched.query().map_err(submission)
    }

    pub fn bind(
        &mut self,
        device: &Device,
        node: usize,
        launch: &DirectLaunch<'_>,
        enabled: bool,
    ) -> Result<(), ExecutionError> {
        if enabled {
            let mut formed = FormedLaunch::form(device, launch, true)?;
            let current = &mut self.nodes[node];
            assert!(
                formed.edge == current.launch.edge,
                "a graph's launch binds only parameters: its shape fixes its edges"
            );
            if formed != current.launch {
                let mut parameters = formed.parameters();
                let params = formed.node(&mut parameters);
                self.exec
                    .raw()
                    .set_kernel(self.graph.node(node), &params)
                    .map_err(submission)?;
                current.launch = formed;
            }
        }
        self.set_enabled(node, enabled)
    }

    pub fn external_ops(&self) -> usize {
        self.external_ops.len()
    }

    pub fn bind_external_op(
        &mut self,
        index: usize,
        op: &DirectExternalOp,
    ) -> Result<(), ExecutionError> {
        let current = &mut self.external_ops[index];
        if current == op {
            return Ok(());
        }
        let handle = self.graph.external_op(index);
        match &op.inner {
            DirectExternalOpInner::BatchMemOp(ops) => {
                let raw_ops: Vec<driver::StreamMemOp> = ops
                    .iter()
                    .map(|&(kind, addr, val)| kind.to_raw(addr, val))
                    .collect();
                self.exec
                    .raw()
                    .set_batch_mem_ops(handle, &raw_ops)
                    .map_err(submission)?;
            }
            DirectExternalOpInner::Kernel {
                function,
                grid,
                block,
                shared_bytes,
                param_bytes,
                param_offsets,
                ..
            } => {
                DirectExternalOp::with_kernel_params(
                    *function,
                    *grid,
                    *block,
                    *shared_bytes,
                    param_bytes,
                    param_offsets,
                    |node_params| self.exec.raw().set_kernel(handle, node_params),
                )?
                .map_err(submission)?;
            }
            DirectExternalOpInner::MemcpyDtoH {
                dst_host,
                src_dev,
                bytes,
            } => {
                let params =
                    driver::Memcpy1DParams::device_to_host(*dst_host as *mut u8, *src_dev, *bytes);
                self.exec
                    .raw()
                    .set_memcpy(handle, &params)
                    .map_err(submission)?;
            }
            DirectExternalOpInner::MemcpyHtoD {
                dst_dev,
                src_host,
                bytes,
            } => {
                let params =
                    driver::Memcpy1DParams::host_to_device(*dst_dev, *src_host as *const u8, *bytes);
                self.exec
                    .raw()
                    .set_memcpy(handle, &params)
                    .map_err(submission)?;
            }
        }
        *current = op.clone();
        Ok(())
    }

    pub fn bind_upload(
        &mut self,
        dst_id: u64,
        dst_device: u64,
        src_id: u64,
        src_host: *const u8,
        bytes: u64,
    ) -> Result<(), ExecutionError> {
        self.bind_upload_at(0, dst_id, dst_device, src_id, src_host, bytes)
    }

    pub fn bind_upload_at(
        &mut self,
        index: usize,
        dst_id: u64,
        dst_device: u64,
        src_id: u64,
        src_host: *const u8,
        bytes: u64,
    ) -> Result<(), ExecutionError> {
        let Some(current) = self.uploads.get_mut(index) else {
            panic!("DirectGraph::bind_upload_at: graph has no upload mirror node {index}");
        };
        let handle = self
            .graph
            .upload_node_at(index)
            .expect("upload mirror handle matches DirectGraph::uploads");
        if bytes == 0 {
            return self.disable_upload_at(index);
        }
        let count = usize::try_from(bytes).map_err(|_| {
            ExecutionError::SubmissionFailed(
                "a graph upload mirror exceeds the host's address space".into(),
            )
        })?;
        let src_addr = src_host as usize;
        if (
            current.dst_id,
            current.dst_device,
            current.src_id,
            current.src_host,
            current.bytes,
        ) != (dst_id, dst_device, src_id, src_addr, count)
        {
            self.exec
                .raw()
                .set_upload(handle, dst_device, src_host, count)
                .map_err(submission)?;
            current.dst_id = dst_id;
            current.dst_device = dst_device;
            current.src_id = src_id;
            current.src_host = src_addr;
            current.bytes = count;
        }
        if !current.enabled {
            self.exec
                .raw()
                .set_enabled(handle, true)
                .map_err(submission)?;
            current.enabled = true;
        }
        Ok(())
    }

    pub fn disable_upload(&mut self) -> Result<(), ExecutionError> {
        self.disable_upload_at(0)
    }

    pub fn disable_upload_at(&mut self, index: usize) -> Result<(), ExecutionError> {
        let Some(current) = self.uploads.get_mut(index) else {
            return Ok(());
        };
        let handle = self
            .graph
            .upload_node_at(index)
            .expect("upload mirror handle matches DirectGraph::uploads");
        if (current.dst_id, current.src_id) != (0, 0) {
            self.exec
                .raw()
                .set_upload(
                    handle,
                    current.placeholder_dst,
                    current.placeholder_src as *const u8,
                    4,
                )
                .map_err(submission)?;
            current.dst_id = 0;
            current.dst_device = current.placeholder_dst;
            current.src_id = 0;
            current.src_host = current.placeholder_src;
            current.bytes = 4;
        }
        if current.enabled {
            self.exec
                .raw()
                .set_enabled(handle, false)
                .map_err(submission)?;
            current.enabled = false;
        }
        Ok(())
    }

    pub fn disable(&mut self, node: usize) -> Result<(), ExecutionError> {
        self.set_enabled(node, false)
    }

    fn set_enabled(&mut self, node: usize, enabled: bool) -> Result<(), ExecutionError> {
        let current = &mut self.nodes[node];
        if !enabled && current.launch != current.placeholder {
            let mut restored = current.placeholder.clone();
            let mut parameters = restored.parameters();
            let params = restored.node(&mut parameters);
            self.exec
                .raw()
                .set_kernel(self.graph.node(node), &params)
                .map_err(submission)?;
            current.launch = restored;
        }
        if enabled != current.enabled {
            self.exec
                .raw()
                .set_enabled(self.graph.node(node), enabled)
                .map_err(submission)?;
            current.enabled = enabled;
        }
        Ok(())
    }
}

pub struct HostWord {
    id: u64,
    mapped: driver::HostMapped,
    wake: Arc<Wake>,
}

pub(crate) struct Wake {
    generation: Mutex<u64>,
    changed: Condvar,
}

impl Wake {
    fn new() -> Self {
        Self {
            generation: Mutex::new(0),
            changed: Condvar::new(),
        }
    }

    fn notify(&self) {
        let mut generation = self.generation.lock().expect("host word wake lock");
        *generation = generation.wrapping_add(1);
        drop(generation);
        self.changed.notify_all();
    }

    fn wait(&self, reached: impl Fn() -> bool, timeout: std::time::Duration) -> bool {
        if reached() {
            return true;
        }
        let deadline = std::time::Instant::now() + timeout;
        let mut spins = 0u32;
        loop {
            if reached() {
                return true;
            }
            let Some(left) = deadline.checked_duration_since(std::time::Instant::now()) else {
                return false;
            };
            if spins < 64 {
                std::hint::spin_loop();
                spins += 1;
            } else if spins < 128 {
                std::thread::yield_now();
                spins += 1;
            } else {
                let seen = *self.generation.lock().expect("host word wake lock");
                if reached() {
                    return true;
                }
                let guard = self.generation.lock().expect("host word wake lock");
                if *guard != seen {
                    continue;
                }
                let _ = self
                    .changed
                    .wait_timeout(guard, left.min(std::time::Duration::from_micros(200)))
                    .expect("host word wake lock");
            }
        }
    }
}

impl HostWord {
    pub fn new(device: &Device) -> Result<Self, ExecutionError> {
        Self::on(device.context(), &device.stores().host.own())
    }

    pub(crate) fn on(
        context: &Arc<driver::Context>,
        entry: &Arc<dyn seismic_memory::entry::Entry>,
    ) -> Result<Self, ExecutionError> {
        let mapped = driver::HostMapped::new(context, entry, 4)?;
        mapped.write_at(0, &0u32.to_le_bytes());
        Ok(Self {
            id: NEXT_HOST_WORD_ID.fetch_add(1, Ordering::Relaxed),
            mapped,
            wake: Arc::new(Wake::new()),
        })
    }

    pub(crate) fn wake(&self) {
        self.wake.notify();
    }

    pub fn wait(&self, reached: impl Fn(u32) -> bool, timeout: std::time::Duration) -> bool {
        self.wake.wait(|| reached(self.load()), timeout)
    }

    fn atomic(&self) -> &std::sync::atomic::AtomicU32 {
        unsafe { &*self.mapped.host().cast::<std::sync::atomic::AtomicU32>() }
    }

    pub fn store(&self, value: u32) {
        self.atomic().store(value, Ordering::Release);
        self.wake.notify();
    }

    pub fn load(&self) -> u32 {
        self.atomic().load(Ordering::Acquire)
    }

    pub fn identity(&self) -> u64 {
        self.id
    }

    pub fn device_address(&self) -> u64 {
        self.mapped.device
    }

    pub fn host_pointer(&self) -> *const u8 {
        self.mapped.host().cast_const()
    }
}

pub struct Stamps {
    id: u64,
    events: Vec<Arc<Event>>,
}

impl Stamps {
    pub fn new(device: &Device, marks: usize) -> Result<Self, ExecutionError> {
        let events = (0..marks)
            .map(|_| {
                Event::stamp(device.context())
                    .map(Arc::new)
                    .map_err(submission)
            })
            .collect::<Result<_, _>>()?;
        Ok(Self {
            id: NEXT_STAMPS_ID.fetch_add(1, Ordering::Relaxed),
            events,
        })
    }

    pub fn identity(&self) -> u64 {
        self.id
    }

    pub fn seconds(&self, from: usize, to: usize) -> Result<f64, ExecutionError> {
        self.events[to].synchronize().map_err(submission)?;
        Event::elapsed_ns(&self.events[from], &self.events[to])
            .map(|nanoseconds| nanoseconds / 1e9)
            .map_err(submission)
    }
}

struct BatchFence {
    stream: Option<Arc<driver::Stream>>,
}

impl BatchFence {
    fn idle() -> Self {
        Self { stream: None }
    }

    fn arm(&mut self, stream: &Arc<driver::Stream>) {
        if self.stream.is_none() {
            self.stream = Some(Arc::clone(stream));
        }
    }

    fn disarm(mut self) {
        self.stream = None;
    }
}

impl Drop for BatchFence {
    fn drop(&mut self) {
        if let Some(stream) = &self.stream {
            let _ = stream.synchronize();
        }
    }
}

pub struct DirectBatch {
    fence: BatchFence,
    device: Device,
    stream: Arc<driver::Stream>,
    start: Option<Event>,
    started: bool,
    marks: Option<Vec<Option<Event>>>,
    replayed: Vec<Arc<GraphExecOwner>>,
    waited: Vec<Arc<PooledEvent>>,
    host_gated: Option<driver::HostGatedFlightGuard>,
    has_host_gated_work: bool,
}

impl DirectBatch {
    pub fn new(device: &Device, stream: crate::NativeStream) -> Result<Self, ExecutionError> {
        let stream = device.native_stream(stream).clone();
        let start = device
            .event_pool()
            .acquire_timed(device.context())
            .map_err(submission)?;
        Ok(Self {
            fence: BatchFence::idle(),
            device: device.clone(),
            stream,
            start: Some(start),
            started: false,
            marks: None,
            replayed: Vec::new(),
            waited: Vec::new(),
            host_gated: None,
            has_host_gated_work: false,
        })
    }

    pub fn unobserved(device: &Device, stream: crate::NativeStream) -> Result<Self, ExecutionError> {
        let stream = device.native_stream(stream).clone();
        Ok(Self {
            fence: BatchFence::idle(),
            device: device.clone(),
            stream,
            start: None,
            started: true,
            marks: None,
            replayed: Vec::new(),
            waited: Vec::new(),
            host_gated: None,
            has_host_gated_work: false,
        })
    }

    pub(crate) fn on_stream(device: &Device, stream: Arc<driver::Stream>) -> Self {
        Self {
            fence: BatchFence::idle(),
            device: device.clone(),
            stream,
            start: None,
            started: true,
            marks: None,
            replayed: Vec::new(),
            waited: Vec::new(),
            host_gated: None,
            has_host_gated_work: false,
        }
    }

    pub fn disarm(self) {
        assert!(
            self.waited.is_empty(),
            "DirectBatch::disarm cannot discard retained cross-stream waits"
        );
        self.fence.disarm();
    }

    pub fn mark_host_gated(&mut self) {
        self.has_host_gated_work = true;
        if self.host_gated.is_none() {
            self.host_gated = Some(self.device.begin_host_gated_flight());
        }
    }

    pub fn is_host_gated(&self) -> bool {
        self.has_host_gated_work
    }

    fn ensure_started(&mut self) -> Result<(), ExecutionError> {
        if !self.started {
            if let Some(ref start) = self.start {
                start.record(&self.stream).map_err(submission)?;
                self.fence.arm(&self.stream);
            }
            self.started = true;
        }
        Ok(())
    }

    pub fn timed(device: &Device, stream: crate::NativeStream) -> Result<Self, ExecutionError> {
        let mut batch = Self::new(device, stream)?;
        batch.marks = Some(Vec::new());
        Ok(batch)
    }

    pub fn follow(&mut self, other: &DirectSubmission) -> Result<(), ExecutionError> {
        self.follow_event(&other.end)
    }

    pub fn follow_event(&mut self, event: &Arc<PooledEvent>) -> Result<(), ExecutionError> {
        let context = self.device.context();
        let _current = context.enter().map_err(submission)?;
        let status = unsafe { context.enqueue().stream_wait_event(self.stream.raw(), event.raw()) };
        context
            .driver
            .check(status, "cross-stream wait")
            .map_err(submission)?;
        self.waited.push(Arc::clone(event));
        self.fence.arm(&self.stream);
        Ok(())
    }

    pub fn skip(&mut self) {
        if let Some(marks) = &mut self.marks {
            marks.push(None);
        }
    }

    pub fn launch(&mut self, launch: &DirectLaunch<'_>) -> Result<(), ExecutionError> {
        if launch.is_empty() {
            self.skip();
            return Ok(());
        }
        let mut formed = FormedLaunch::form(&self.device, launch, true)?;
        self.ensure_started()?;
        if let Some(marks) = &mut self.marks {
            let mark = self
                .device
                .event_pool()
                .acquire_timed(self.device.context())
                .map_err(submission)?;
            mark.record(&self.stream).map_err(submission)?;
            marks.push(Some(mark));
        }
        let mut parameters = formed.parameters();
        let context = self.device.context();
        let _current = context.enter().map_err(submission)?;
        let issue = context.enqueue();
        let driver = &context.driver;
        let status = unsafe {
            issue.launch(
                false,
                formed.function,
                formed.grid,
                formed.block,
                formed.shared_bytes,
                self.stream.raw(),
                parameters.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        driver
            .check(status, "native kernel launch")
            .map_err(|e| self.device.classify_submission(e))?;
        self.fence.arm(&self.stream);
        Ok(())
    }

    pub fn copy(&mut self, destination: u64, source: u64, bytes: u64) -> Result<(), ExecutionError> {
        if bytes == 0 {
            return Ok(());
        }
        let count = usize::try_from(bytes).map_err(|_| {
            ExecutionError::SubmissionFailed("a device copy exceeds the host's address space".into())
        })?;
        self.ensure_started()?;
        let context = self.device.context();
        let _current = context
            .enter()
            .map_err(|e| self.device.classify_submission(e))?;
        let status = unsafe {
            context
                .enqueue()
                .memcpy_device_async(destination, source, count, self.stream.raw())
        };
        context
            .driver
            .check(status, "device copy")
            .map_err(|e| self.device.classify_submission(e))?;
        self.fence.arm(&self.stream);
        Ok(())
    }

    /// # Safety
    /// Caller upholds live pinned host `source` and device `destination` until completion.
    pub unsafe fn upload(
        &mut self,
        destination: u64,
        source: *const u8,
        bytes: u64,
    ) -> Result<(), ExecutionError> {
        if bytes == 0 {
            return Ok(());
        }
        let count = usize::try_from(bytes).map_err(|_| {
            ExecutionError::SubmissionFailed("a host upload exceeds the host's address space".into())
        })?;
        self.ensure_started()?;
        let context = self.device.context();
        let _current = context
            .enter()
            .map_err(|e| self.device.classify_submission(e))?;
        let status = unsafe {
            context
                .enqueue()
                .upload_async(destination, source.cast(), count, self.stream.raw())
        };
        context
            .driver
            .check(status, "host-to-device copy")
            .map_err(|e| self.device.classify_submission(e))?;
        self.fence.arm(&self.stream);
        Ok(())
    }

    pub fn write_u64(&mut self, destination: u64, value: u64) -> Result<(), ExecutionError> {
        if destination % 8 != 0 {
            return Err(ExecutionError::SubmissionFailed(
                "a device word is not 8-byte aligned".into(),
            ));
        }
        self.ensure_started()?;
        let context = self.device.context();
        let _current = context
            .enter()
            .map_err(|e| self.device.classify_submission(e))?;
        for (offset, half) in [(0, value as u32), (4, (value >> 32) as u32)] {
            let status = unsafe {
                context
                    .enqueue()
                    .memset_d32_async(destination + offset, half, 1, self.stream.raw())
            };
            context
                .driver
                .check(status, "device word write")
                .map_err(|e| self.device.classify_submission(e))?;
            self.fence.arm(&self.stream);
        }
        Ok(())
    }

    pub fn stamp(&mut self, stamps: &Stamps, mark: usize) -> Result<(), ExecutionError> {
        self.ensure_started()?;
        stamps.events[mark]
            .record(&self.stream)
            .map_err(submission)?;
        self.fence.arm(&self.stream);
        Ok(())
    }

    pub fn wait_word(&mut self, word: &HostWord, value: u32) -> Result<(), ExecutionError> {
        let acquired_host_gated = if self.host_gated.is_none() {
            let unblocked = self
                .device
                .event_pool()
                .acquire_stream_sync(self.stream.context())
                .map_err(submission)?;
            self.host_gated = Some(self.device.begin_host_gated_flight());
            Some(unblocked)
        } else {
            None
        };
        if let Err(err) = self.word_operation(
            word,
            value,
            driver::WordOperation::Wait.flags(),
            |issue, stream, address, value, flags| unsafe {
                issue.wait_value_32(stream, address, value, flags)
            },
        ) {
            if acquired_host_gated.is_some() {
                self.host_gated = None;
            }
            return Err(err);
        }
        self.has_host_gated_work = true;
        if let Some(unblocked) = acquired_host_gated {
            unblocked.record(&self.stream).map_err(submission)?;
            self.stream.flush_submission().map_err(submission)?;
            if let Some(guard) = self.host_gated.take() {
                guard.release_when(move || unblocked.query().unwrap_or(true));
            }
        } else {
            self.stream.flush_submission().map_err(submission)?;
        }
        Ok(())
    }

    pub fn write_word(&mut self, word: &HostWord, value: u32) -> Result<(), ExecutionError> {
        self.word_operation(
            word,
            value,
            driver::WordOperation::Write.flags(),
            |issue, stream, address, value, flags| unsafe {
                issue.write_value_32(stream, address, value, flags)
            },
        )?;
        self.stream.flush_submission().map_err(submission)
    }

    fn word_operation(
        &mut self,
        word: &HostWord,
        value: u32,
        flags: u32,
        operation: impl FnOnce(
            &crate::enqueue::Enqueue,
            Handle,
            u64,
            u32,
            std::ffi::c_uint,
        ) -> Option<std::ffi::c_int>,
    ) -> Result<(), ExecutionError> {
        self.ensure_started()?;
        let context = self.device.context();
        let _current = context.enter().map_err(submission)?;
        let status = operation(
            context.enqueue(),
            self.stream.raw(),
            word.mapped.device,
            value,
            flags,
        )
        .ok_or_else(|| {
            ExecutionError::SubmissionFailed(
                "the HIP runtime lacks stream memory operations".into(),
            )
        })?;
        context
            .driver
            .check(status, "stream memory operation")
            .map_err(submission)?;
        self.fence.arm(&self.stream);
        Ok(())
    }

    pub fn external_op(&mut self, op: &DirectExternalOp) -> Result<(), ExecutionError> {
        if op.is_host_gated() {
            self.mark_host_gated();
        }
        self.ensure_started()?;
        let context = self.device.context();
        let _current = context.enter().map_err(submission)?;
        match &op.inner {
            DirectExternalOpInner::BatchMemOp(ops) => {
                if ops.is_empty() {
                    return Ok(());
                }
                if let Some(batch_fn) = context.driver.stream_batch_mem_op {
                    let mut raw_ops: Vec<driver::StreamMemOp> = ops
                        .iter()
                        .map(|&(kind, addr, val)| kind.to_raw(addr, val))
                        .collect();
                    let count = std::ffi::c_uint::try_from(raw_ops.len()).map_err(|_| {
                        ExecutionError::SubmissionFailed("batch mem op count exceeds u32".into())
                    })?;
                    let status =
                        unsafe { batch_fn(self.stream.raw(), count, raw_ops.as_mut_ptr(), 0) };
                    context
                        .driver
                        .check(status, "stream batch mem op")
                        .map_err(submission)?;
                } else {
                    for &(kind, addr, val) in ops {
                        let status = match kind {
                            BatchOpKind::WaitGeq => unsafe {
                                context.enqueue().wait_value_32(self.stream.raw(), addr, val, 0)
                            },
                            BatchOpKind::WaitEq => unsafe {
                                context.enqueue().wait_value_32(self.stream.raw(), addr, val, 1)
                            },
                            BatchOpKind::Write => unsafe {
                                context.enqueue().write_value_32(self.stream.raw(), addr, val, 0)
                            },
                        }
                        .ok_or_else(|| {
                            ExecutionError::SubmissionFailed(
                                "HIP runtime lacks stream memory operations".into(),
                            )
                        })?;
                        context
                            .driver
                            .check(status, "stream mem op")
                            .map_err(submission)?;
                    }
                }
            }
            DirectExternalOpInner::Kernel {
                function,
                grid,
                block,
                shared_bytes,
                param_bytes,
                param_offsets,
                ..
            } => {
                let mut params = DirectExternalOp::kernel_param_ptrs(param_bytes, param_offsets)?;
                let status = unsafe {
                    context.enqueue().launch(
                        false,
                        function.raw(),
                        *grid,
                        *block,
                        *shared_bytes,
                        self.stream.raw(),
                        params.as_mut_ptr(),
                        std::ptr::null_mut(),
                    )
                };
                context
                    .driver
                    .check(status, "external kernel launch")
                    .map_err(submission)?;
            }
            DirectExternalOpInner::MemcpyDtoH {
                dst_host,
                src_dev,
                bytes,
            } => {
                if *bytes > 0 {
                    let status = unsafe {
                        context.enqueue().download_async(
                            (*dst_host as *mut u8).cast(),
                            *src_dev,
                            *bytes,
                            self.stream.raw(),
                        )
                    };
                    context
                        .driver
                        .check(status, "external memcpy DtoH")
                        .map_err(submission)?;
                }
            }
            DirectExternalOpInner::MemcpyHtoD {
                dst_dev,
                src_host,
                bytes,
            } => {
                if *bytes > 0 {
                    let status = unsafe {
                        context.enqueue().upload_async(
                            *dst_dev,
                            (*src_host as *const u8).cast(),
                            *bytes,
                            self.stream.raw(),
                        )
                    };
                    context
                        .driver
                        .check(status, "external memcpy HtoD")
                        .map_err(submission)?;
                }
            }
        }
        self.fence.arm(&self.stream);
        Ok(())
    }

    pub fn replay(&mut self, graph: &DirectGraph) -> Result<(), ExecutionError> {
        assert!(
            self.marks.is_none(),
            "DirectBatch::replay precondition: a timed batch times each launch"
        );
        self.ensure_started()?;
        let is_host_gated = graph.is_host_gated();
        let acquired_host_gated = is_host_gated && self.host_gated.is_none();
        if acquired_host_gated {
            self.host_gated = Some(self.device.begin_host_gated_flight());
        }
        if let Err(err) = graph.exec.raw().launch(&self.stream) {
            if acquired_host_gated {
                self.host_gated = None;
            }
            return Err(self.device.classify_submission(err));
        }
        if is_host_gated {
            self.has_host_gated_work = true;
        }
        if !self
            .replayed
            .iter()
            .any(|replayed| Arc::ptr_eq(replayed, &graph.exec))
        {
            self.replayed.push(graph.exec.clone());
        }
        self.fence.arm(&self.stream);
        graph.launched.record(&self.stream).map_err(submission)?;
        if is_host_gated {
            self.stream.flush_submission().map_err(submission)?;
        }
        Ok(())
    }

    pub fn commit(self) -> Result<DirectSubmission, ExecutionError> {
        self.end(true)
    }

    pub fn commit_no_sync(self) -> Result<DirectSubmission, ExecutionError> {
        self.end(false)
    }

    pub fn abandon(mut self) -> Result<Option<DirectSubmission>, ExecutionError> {
        if !self.started {
            if self.waited.is_empty() || self.stream.synchronize().is_ok() {
                self.fence.disarm();
            } else {
                self.fence.disarm();
                std::mem::forget(std::mem::take(&mut self.waited));
            }
            return Ok(None);
        }
        self.marks = None;
        self.end(true).map(Some)
    }

    pub fn abandon_no_sync(mut self) -> Result<Option<DirectSubmission>, ExecutionError> {
        if !self.started {
            self.fence.disarm();
            if !self.waited.is_empty() {
                std::mem::forget(std::mem::take(&mut self.waited));
            }
            return Ok(None);
        }
        self.marks = None;
        self.end(false).map(Some)
    }

    pub fn launch_whole_step_no_sync(
        device: &Device,
        stream_kind: crate::NativeStream,
        graph: &DirectGraph,
        after: &[&DirectSubmission],
        inject_post_launch_event_fail: bool,
    ) -> Result<DirectSubmission, WholeStepLaunchError> {
        let stream = device.native_stream(stream_kind).clone();
        let pool = device.event_pool().clone();
        let context = device.context();
        let _current = context
            .enter()
            .map_err(|e| WholeStepLaunchError::NotSubmitted(submission(e)))?;
        let end = pool
            .acquire_sync_pooled(context)
            .map_err(|e| WholeStepLaunchError::NotSubmitted(submission(e)))?;
        let mut waited = Vec::with_capacity(after.len());
        if !after.is_empty() {
            for other in after {
                let status = unsafe {
                    context
                        .enqueue()
                        .stream_wait_event(stream.raw(), other.end().raw())
                };
                if let Err(e) = context.driver.check(status, "whole-step cross-stream wait") {
                    if !waited.is_empty() {
                        std::mem::forget(waited);
                    }
                    return Err(WholeStepLaunchError::NotSubmitted(submission(e)));
                }
                waited.push(Arc::clone(&other.end));
            }
        }
        let host_gated = graph.host_gated.then(|| device.begin_host_gated_flight());
        let done_event = if host_gated.is_some() {
            match pool.acquire_stream_sync(device.context()) {
                Ok(ev) => Some(ev),
                Err(e) => {
                    if !waited.is_empty() {
                        std::mem::forget(waited);
                    }
                    return Err(WholeStepLaunchError::NotSubmitted(submission(e)));
                }
            }
        } else {
            None
        };
        if let Err(e) = graph.exec.raw().launch(&stream) {
            if !waited.is_empty() {
                std::mem::forget(waited);
            }
            return Err(WholeStepLaunchError::NotSubmitted(submission(e)));
        }
        let replayed = vec![Arc::clone(&graph.exec)];
        let post_launch: Result<(), ExecutionError> = (|| {
            if inject_post_launch_event_fail {
                return Err(ExecutionError::SubmissionFailed(
                    "injected post-launch event record failure on whole-step graph".into(),
                ));
            }
            if let Some(done) = &done_event {
                done.record(&stream).map_err(submission)?;
            }
            end.record(&stream).map_err(submission)?;
            stream.flush_submission().map_err(submission)?;
            Ok(())
        })();
        if let Err(e) = post_launch {
            end.disable_recycle();
            quarantine_execs(replayed);
            std::mem::forget(host_gated);
            if !waited.is_empty() {
                std::mem::forget(waited);
            }
            return Err(WholeStepLaunchError::IssuedUnfenced(e));
        }
        if let (Some(guard), Some(done)) = (host_gated, done_event) {
            guard.release_when(move || matches!(done.query(), Ok(true)));
        }
        Ok(DirectSubmission {
            pool,
            start: None,
            end: Arc::new(end),
            marks: None,
            complete: std::sync::atomic::AtomicBool::new(false),
            replayed,
            waited: (!waited.is_empty()).then(|| Box::new(Mutex::new(waited))),
        })
    }

    fn end(self, sync_on_error: bool) -> Result<DirectSubmission, ExecutionError> {
        let Self {
            fence,
            device,
            stream,
            start,
            started,
            marks,
            replayed,
            waited,
            host_gated,
            has_host_gated_work: _,
        } = self;
        let end_timed = start.is_some();
        let pool = device.event_pool().clone();
        let host_done = if host_gated.is_some() {
            Some(pool.acquire_stream_sync(device.context()))
        } else {
            None
        };
        let end = if end_timed {
            pool.acquire_timed_pooled(device.context())
        } else {
            pool.acquire_sync_pooled(device.context())
        }
        .and_then(|end| {
            if !started {
                if let Some(ref start) = start {
                    start.record(&stream)?;
                }
            }
            let done = match host_done {
                Some(Ok(done)) => {
                    done.record(&stream)?;
                    Some(done)
                }
                Some(Err(error)) => return Err(error),
                None => None,
            };
            end.record(&stream)?;
            stream.flush_submission()?;
            Ok((end, done))
        });
        match end {
            Ok((end, done)) => {
                fence.disarm();
                if let (Some(guard), Some(done)) = (host_gated, done) {
                    guard.release_when(move || done.query().unwrap_or(true));
                }
                Ok(DirectSubmission {
                    pool,
                    start,
                    end: Arc::new(end),
                    marks,
                    complete: std::sync::atomic::AtomicBool::new(false),
                    replayed,
                    waited: (!waited.is_empty()).then(|| Box::new(Mutex::new(waited))),
                })
            }
            Err(error) => {
                fence.disarm();
                if !sync_on_error {
                    std::mem::forget(host_gated);
                    if !waited.is_empty() {
                        std::mem::forget(waited);
                    }
                    quarantine_execs(replayed);
                    return Err(device.classify_submission(error));
                }
                let sync = stream.synchronize();
                Err(match sync {
                    Ok(()) => {
                        drop(host_gated);
                        drop(waited);
                        device.classify_submission(error)
                    }
                    Err(waited_err) => {
                        std::mem::forget(host_gated);
                        if !waited.is_empty() {
                            std::mem::forget(waited);
                        }
                        quarantine_execs(replayed);
                        ExecutionError::IssueAndCompletionFailed {
                            issue: Box::new(device.classify_submission(error)),
                            completion: Box::new(device.classify_submission(waited_err)),
                        }
                    }
                })
            }
        }
    }
}

#[derive(Debug)]
pub enum WholeStepLaunchError {
    NotSubmitted(ExecutionError),
    IssuedUnfenced(ExecutionError),
}

pub struct TimelineAnchor {
    event: Event,
    host_seconds: f64,
}

unsafe impl Send for TimelineAnchor {}
unsafe impl Sync for TimelineAnchor {}

impl TimelineAnchor {
    pub fn record(
        device: &Device,
        host_clock: impl FnOnce() -> f64,
    ) -> Result<Self, ExecutionError> {
        let event = Event::new(device.context()).map_err(submission)?;
        event.record(device.stream()).map_err(submission)?;
        event.synchronize().map_err(submission)?;
        Ok(Self {
            event,
            host_seconds: host_clock(),
        })
    }

    fn place(&self, event: &Event) -> Result<f64, ExecutionError> {
        Event::elapsed_ns(&self.event, event)
            .map(|nanoseconds| self.host_seconds + nanoseconds / 1e9)
            .map_err(submission)
    }
}

pub struct DirectSubmission {
    pool: Arc<crate::executor::EventPool>,
    start: Option<Event>,
    end: Arc<PooledEvent>,
    marks: Option<Vec<Option<Event>>>,
    complete: std::sync::atomic::AtomicBool,
    replayed: Vec<Arc<GraphExecOwner>>,
    waited: Option<Box<Mutex<Vec<Arc<PooledEvent>>>>>,
}

unsafe impl Send for DirectSubmission {}
unsafe impl Sync for DirectSubmission {}

impl DirectSubmission {
    fn end(&self) -> &Event {
        &self.end
    }

    fn release_waited(&self) {
        if let Some(waited) = &self.waited {
            let drained = std::mem::take(&mut *waited.lock().expect("DirectSubmission waited lock"));
            drop(drained);
        }
    }

    pub fn completion_event(&self) -> &Event {
        self.end()
    }

    pub fn completion_event_arc(&self) -> Arc<PooledEvent> {
        Arc::clone(&self.end)
    }

    pub fn completed(&self) -> Result<bool, ExecutionError> {
        use std::sync::atomic::Ordering::Relaxed;
        if self.complete.load(Relaxed) {
            return Ok(true);
        }
        let complete = self.end().query().map_err(submission)?;
        if complete && !self.complete.swap(true, Ordering::AcqRel) {
            self.release_waited();
        }
        Ok(complete)
    }

    pub fn finish(&self) -> Result<(), ExecutionError> {
        if !self.complete.load(std::sync::atomic::Ordering::Relaxed) {
            self.end().synchronize().map_err(submission)?;
            if !self.complete.swap(true, Ordering::AcqRel) {
                self.release_waited();
            }
        }
        Ok(())
    }

    pub fn device_seconds(&self) -> Result<f64, ExecutionError> {
        let start = self.start.as_ref().ok_or_else(|| {
            ExecutionError::SubmissionFailed("submission was not observed for device timing".into())
        })?;
        Event::elapsed_ns(start, self.end())
            .map(|nanoseconds| nanoseconds / 1e9)
            .map_err(submission)
    }

    pub fn device_interval(&self, anchor: &TimelineAnchor) -> Result<(f64, f64), ExecutionError> {
        let start = self.start.as_ref().ok_or_else(|| {
            ExecutionError::SubmissionFailed("submission was not observed for device timing".into())
        })?;
        Ok((anchor.place(start)?, anchor.place(self.end())?))
    }

    pub fn launch_intervals(
        &self,
        anchor: &TimelineAnchor,
    ) -> Result<Option<Vec<Option<(f64, f64)>>>, ExecutionError> {
        let Some(marks) = &self.marks else {
            return Ok(None);
        };
        let mut intervals = Vec::with_capacity(marks.len());
        for (index, mark) in marks.iter().enumerate() {
            let Some(mark) = mark else {
                intervals.push(None);
                continue;
            };
            let end = marks[index + 1..]
                .iter()
                .flatten()
                .next()
                .unwrap_or_else(|| self.end());
            intervals.push(Some((anchor.place(mark)?, anchor.place(end)?)));
        }
        Ok(Some(intervals))
    }
}

impl Drop for DirectSubmission {
    fn drop(&mut self) {
        let completed = if self.complete.load(Ordering::Relaxed) {
            true
        } else {
            self.end.synchronize().is_ok()
        };
        if !completed {
            self.end.disable_recycle();
            quarantine_execs(std::mem::take(&mut self.replayed));
            if let Some(waited) = self.waited.take() {
                std::mem::forget(waited);
            }
        } else {
            self.release_waited();
            if let Some(start) = self.start.take() {
                self.pool.release_timed(start);
            }
            if let Some(marks) = self.marks.take() {
                for mark in marks.into_iter().flatten() {
                    self.pool.release_timed(mark);
                }
            }
        }
    }
}

fn graph_driver_error(
    required: u64,
    reading: impl FnOnce() -> seismic_compiler::errors::RefusalReading,
    error: driver::DriverError,
) -> ExecutionError {
    crate::executor::classify_driver_error(error, required, reading)
}
