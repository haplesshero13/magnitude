//! Minimal dynamically loaded AMD HIP runtime/driver ABI (`libamdhip64.so`).
//! Symbols are resolved once per process; every owned object keeps its driver
//! and primary context alive. No ROCm headers or libraries are required to
//! build this crate, so it builds on hosts without ROCm and fails at device
//! discovery instead.
//!
//! Contexts: the backend uses each device's *primary* context, retained by
//! ordinal (`hipDevicePrimaryCtxRetain` / `hipCtxSetCurrent`). The current
//! context binding is thread-local runtime state, so every entry point makes
//! the context current for the duration of the call ([`Context::enter`]).

use libloading::Library;
use seismic_memory::entry::{Backed, Change, Charge, DropInChange, Entry, ScopedDrop, Wiring};
use std::collections::VecDeque;
use std::ffi::{c_char, c_int, c_uchar, c_uint, c_void, CStr};
use std::fmt;
use std::sync::atomic::{AtomicU32, Ordering as AtomicOrdering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};
use std::time::Duration;

type DeferredFlightDone = Box<dyn Fn() -> bool + Send>;

#[derive(Default)]
struct MemoryGateState {
    active_host_gated: u32,
    deferred_flights: VecDeque<DeferredFlightDone>,
    changing_memory_waiting: u32,
    changing_memory_active: bool,
}

#[derive(Default)]
struct MemoryGate {
    state: Mutex<MemoryGateState>,
    changed: Condvar,
    active_host_gated: AtomicU32,
    changing_memory_pending: AtomicU32,
}

impl MemoryGate {
    fn sync_pending_locked(&self, state: &MemoryGateState) {
        let pending = state
            .changing_memory_waiting
            .saturating_add(u32::from(state.changing_memory_active));
        self.changing_memory_pending
            .store(pending, AtomicOrdering::Release);
    }

    fn prune_deferred_locked(&self, state: &mut MemoryGateState) -> Vec<DeferredFlightDone> {
        if state.deferred_flights.is_empty() {
            return Vec::new();
        }
        let mut done = Vec::new();
        let mut remaining = VecDeque::with_capacity(state.deferred_flights.len());
        while let Some(pred) = state.deferred_flights.pop_front() {
            if pred() {
                done.push(pred);
            } else {
                remaining.push_back(pred);
            }
        }
        state.deferred_flights = remaining;
        if !done.is_empty() {
            state.active_host_gated = state.active_host_gated.saturating_sub(done.len() as u32);
            self.active_host_gated
                .store(state.active_host_gated, AtomicOrdering::Release);
            if state.active_host_gated == 0 && state.changing_memory_waiting > 0 {
                self.changed.notify_all();
            }
        }
        done
    }
}

pub(crate) struct ChangingMemoryGuard<'a> {
    gate: &'a MemoryGate,
}

impl Drop for ChangingMemoryGuard<'_> {
    fn drop(&mut self) {
        let mut state = self
            .gate
            .state
            .lock()
            .expect("a device's driver memory gate lock is never poisoned");
        state.changing_memory_active = false;
        self.gate.sync_pending_locked(&state);
        self.gate.changed.notify_all();
    }
}

/// RAII permit held while a GPU compute stream has an unresolved host-signaled
/// `WAIT_VALUE_32` gate in flight. Defers background HIP memory-management
/// calls (`Context::changing_memory`) until the gate is signaled or self-gated.
pub struct HostGatedFlightGuard {
    stack: Arc<StackGrowth>,
    released: bool,
}

impl HostGatedFlightGuard {
    pub(crate) fn release_when(mut self, done: impl Fn() -> bool + Send + 'static) {
        self.released = true;
        let gate = &self.stack.memory_gate;
        let retired = {
            let mut state = gate
                .state
                .lock()
                .expect("a device's driver memory gate lock is never poisoned");
            state.deferred_flights.push_back(Box::new(done));
            let retired = gate.prune_deferred_locked(&mut state);
            if state.changing_memory_waiting > 0 {
                gate.changed.notify_all();
            }
            retired
        };
        drop(retired);
    }
}

impl Drop for HostGatedFlightGuard {
    fn drop(&mut self) {
        if self.released {
            return;
        }
        let gate = &self.stack.memory_gate;
        let mut state = gate
            .state
            .lock()
            .expect("a device's driver memory gate lock is never poisoned");
        state.active_host_gated = state.active_host_gated.saturating_sub(1);
        gate.active_host_gated
            .store(state.active_host_gated, AtomicOrdering::Release);
        if state.changing_memory_waiting > 0
            && (state.active_host_gated == 0 || !state.deferred_flights.is_empty())
        {
            gate.changed.notify_all();
        }
    }
}

pub type Handle = *mut c_void;
type ResultCode = c_int;

/// Verified size of `hipDeviceProp_tR0600` on ROCm 6.0+ / 10.2.
const HIP_DEVICE_PROP_R0600_BYTES: usize = 1472;
/// Verified byte offset of `char gcnArchName[256]` inside `hipDeviceProp_tR0600`.
const HIP_DEVICE_PROP_GCN_ARCH_OFFSET: usize = 1160;
const HIP_DEVICE_PROP_GCN_ARCH_LEN: usize = 256;

macro_rules! driver {
    (
        $( $field:ident: $ty:ty => $symbol:literal ),* $(,)?;
        optional { $( $optional:ident: $optional_ty:ty => $optional_symbol:literal ),* $(,)? }
    ) => {
        pub(crate) struct Driver {
            $(pub $field: $ty,)*
            $(pub $optional: Option<$optional_ty>,)*
            pub enqueue: crate::enqueue::Enqueue,
            _library: Library,
        }
        impl Driver {
            fn load_library() -> Result<Self, String> {
                let mut candidates: Vec<String> = Vec::new();
                if let Ok(rocm) = std::env::var("ROCM_PATH") {
                    candidates.push(format!("{rocm}/lib/libamdhip64.so"));
                }
                #[cfg(target_os = "windows")]
                {
                    candidates.push("amdhip64_7.dll".into());
                    candidates.push("amdhip64_6.dll".into());
                    candidates.push("amdhip64.dll".into());
                }
                #[cfg(not(target_os = "windows"))]
                {
                    candidates.push("/opt/rocm/lib/libamdhip64.so".into());
                    candidates.push("libamdhip64.so.7".into());
                    candidates.push("libamdhip64.so.6".into());
                    candidates.push("libamdhip64.so".into());
                }
                let mut errors = Vec::new();
                for name in &candidates {
                    let library = match unsafe { Library::new(name) } {
                        Ok(library) => library,
                        Err(error) => {
                            errors.push(format!("{name}: {error}"));
                            continue;
                        }
                    };
                    unsafe {
                        $(let $field: $ty = *library
                            .get(concat!($symbol, "\0").as_bytes())
                            .map_err(|e| format!("HIP driver symbol {}: {e}", $symbol))?;)*
                        $(let $optional: Option<$optional_ty> = library
                            .get::<$optional_ty>(concat!($optional_symbol, "\0").as_bytes())
                            .ok()
                            .map(|symbol| *symbol);)*
                        let enqueue = crate::enqueue::Enqueue::load(&library)?;
                        let driver = Self { $($field,)* $($optional,)* enqueue, _library: library };
                        driver.check((driver.init)(0), "initialization").map_err(|e| e.to_string())?;
                        return Ok(driver);
                    }
                }
                Err(format!("HIP driver unavailable: {}", errors.join("; ")))
            }
        }
    }
}

driver! {
    init: unsafe extern "C" fn(c_uint) -> ResultCode => "hipInit",
    device_count: unsafe extern "C" fn(*mut c_int) -> ResultCode => "hipGetDeviceCount",
    device_get: unsafe extern "C" fn(*mut c_int, c_int) -> ResultCode => "hipDeviceGet",
    device_name: unsafe extern "C" fn(*mut c_char, c_int, c_int) -> ResultCode => "hipDeviceGetName",
    device_uuid: unsafe extern "C" fn(*mut [u8; 16], c_int) -> ResultCode => "hipDeviceGetUuid",
    device_attribute: unsafe extern "C" fn(*mut c_int, c_int, c_int) -> ResultCode => "hipDeviceGetAttribute",
    device_can_access_peer: unsafe extern "C" fn(*mut c_int, c_int, c_int) -> ResultCode => "hipDeviceCanAccessPeer",
    ctx_enable_peer_access: unsafe extern "C" fn(Handle, c_uint) -> ResultCode => "hipCtxEnablePeerAccess",
    device_total_memory: unsafe extern "C" fn(*mut usize, c_int) -> ResultCode => "hipDeviceTotalMem",
    memory_info: unsafe extern "C" fn(*mut usize, *mut usize) -> ResultCode => "hipMemGetInfo",
    driver_version: unsafe extern "C" fn(*mut c_int) -> ResultCode => "hipDriverGetVersion",
    runtime_version: unsafe extern "C" fn(*mut c_int) -> ResultCode => "hipRuntimeGetVersion",
    primary_context_retain: unsafe extern "C" fn(*mut Handle, c_int) -> ResultCode => "hipDevicePrimaryCtxRetain",
    primary_context_release: unsafe extern "C" fn(c_int) -> ResultCode => "hipDevicePrimaryCtxRelease",
    primary_context_state: unsafe extern "C" fn(c_int, *mut c_uint, *mut c_int) -> ResultCode => "hipDevicePrimaryCtxGetState",
    context_get: unsafe extern "C" fn(*mut Handle) -> ResultCode => "hipCtxGetCurrent",
    context_set: unsafe extern "C" fn(Handle) -> ResultCode => "hipCtxSetCurrent",
    device_get_limit: unsafe extern "C" fn(*mut usize, c_int) -> ResultCode => "hipDeviceGetLimit",
    device_set_limit: unsafe extern "C" fn(c_int, usize) -> ResultCode => "hipDeviceSetLimit",
    stream_create: unsafe extern "C" fn(*mut Handle, c_uint) -> ResultCode => "hipStreamCreateWithFlags",
    stream_destroy: unsafe extern "C" fn(Handle) -> ResultCode => "hipStreamDestroy",
    stream_query: unsafe extern "C" fn(Handle) -> ResultCode => "hipStreamQuery",
    stream_synchronize: unsafe extern "C" fn(Handle) -> ResultCode => "hipStreamSynchronize",
    event_create: unsafe extern "C" fn(*mut Handle, c_uint) -> ResultCode => "hipEventCreateWithFlags",
    event_destroy: unsafe extern "C" fn(Handle) -> ResultCode => "hipEventDestroy",
    event_synchronize: unsafe extern "C" fn(Handle) -> ResultCode => "hipEventSynchronize",
    event_query: unsafe extern "C" fn(Handle) -> ResultCode => "hipEventQuery",
    event_elapsed_time: unsafe extern "C" fn(*mut f32, Handle, Handle) -> ResultCode => "hipEventElapsedTime",
    allocate: unsafe extern "C" fn(*mut u64, usize) -> ResultCode => "hipMalloc",
    allocate_managed: unsafe extern "C" fn(*mut u64, usize, c_uint) -> ResultCode => "hipMallocManaged",
    free: unsafe extern "C" fn(*mut c_void) -> ResultCode => "hipFree",
    allocate_host: unsafe extern "C" fn(*mut *mut c_void, usize) -> ResultCode => "hipMallocHost",
    free_host: unsafe extern "C" fn(*mut c_void) -> ResultCode => "hipHostFree",
    host_alloc: unsafe extern "C" fn(*mut *mut c_void, usize, c_uint) -> ResultCode => "hipHostMalloc",
    host_device_pointer: unsafe extern "C" fn(*mut u64, *mut c_void, c_uint) -> ResultCode => "hipHostGetDevicePointer",
    host_register: unsafe extern "C" fn(*mut c_void, usize, c_uint) -> ResultCode => "hipHostRegister",
    host_unregister: unsafe extern "C" fn(*mut c_void) -> ResultCode => "hipHostUnregister",
    module_load_data: unsafe extern "C" fn(*mut Handle, *const c_void) -> ResultCode => "hipModuleLoadData",
    module_unload: unsafe extern "C" fn(Handle) -> ResultCode => "hipModuleUnload",
    module_function: unsafe extern "C" fn(*mut Handle, Handle, *const c_char) -> ResultCode => "hipModuleGetFunction",
    module_global: unsafe extern "C" fn(*mut u64, *mut usize, Handle, *const c_char) -> ResultCode => "hipModuleGetGlobal",
    function_attribute: unsafe extern "C" fn(*mut c_int, c_int, Handle) -> ResultCode => "hipFuncGetAttribute",
    function_set_attribute: unsafe extern "C" fn(*const c_void, c_int, c_int) -> ResultCode => "hipFuncSetAttribute",
    occupancy_max_active_blocks: unsafe extern "C" fn(*mut c_int, Handle, c_int, usize) -> ResultCode => "hipModuleOccupancyMaxActiveBlocksPerMultiprocessor",
    error_string: unsafe extern "C" fn(ResultCode) -> *const c_char => "hipGetErrorString";
    optional {
        device_properties_r0600: unsafe extern "C" fn(*mut c_void, c_int) -> ResultCode => "hipGetDevicePropertiesR0600",
        device_get_stream_priority_range: unsafe extern "C" fn(*mut c_int, *mut c_int) -> ResultCode => "hipDeviceGetStreamPriorityRange",
        stream_create_with_priority: unsafe extern "C" fn(*mut Handle, c_uint, c_int) -> ResultCode => "hipStreamCreateWithPriority",
        #[allow(dead_code)]
        stream_begin_capture: unsafe extern "C" fn(Handle, c_int) -> ResultCode => "hipStreamBeginCapture",
        #[allow(dead_code)]
        stream_end_capture: unsafe extern "C" fn(Handle, *mut Handle) -> ResultCode => "hipStreamEndCapture",
        graph_add_batch_mem_op_node: unsafe extern "C" fn(*mut Handle, Handle, *const Handle, usize, *const BatchMemOpNodeParams) -> ResultCode => "hipGraphAddBatchMemOpNode",
        graph_exec_batch_mem_op_node_set_params: unsafe extern "C" fn(Handle, Handle, *const BatchMemOpNodeParams) -> ResultCode => "hipGraphExecBatchMemOpNodeSetParams",
        stream_batch_mem_op: unsafe extern "C" fn(Handle, c_uint, *mut StreamMemOp, c_uint) -> ResultCode => "hipStreamBatchMemOp",
        device_get_p2p_attribute: unsafe extern "C" fn(*mut c_int, c_int, c_int, c_int) -> ResultCode => "hipDeviceGetP2PAttribute",
        graph_add_event_wait_node: unsafe extern "C" fn(*mut Handle, Handle, *const Handle, usize, Handle) -> ResultCode => "hipGraphAddEventWaitNode",
        device_luid: unsafe extern "C" fn(*mut c_char, *mut c_uint, c_int) -> ResultCode => "hipDeviceGetLuid",
        graph_create: unsafe extern "C" fn(*mut Handle, c_uint) -> ResultCode => "hipGraphCreate",
        graph_add_kernel_node: unsafe extern "C" fn(*mut Handle, Handle, *const Handle, usize, *const KernelNodeParams) -> ResultCode => "hipGraphAddKernelNode",
        graph_instantiate: unsafe extern "C" fn(*mut Handle, Handle, u64) -> ResultCode => "hipGraphInstantiateWithFlags",
        graph_exec_destroy: unsafe extern "C" fn(Handle) -> ResultCode => "hipGraphExecDestroy",
        graph_destroy: unsafe extern "C" fn(Handle) -> ResultCode => "hipGraphDestroy",
        graph_exec_kernel_node_set_params: unsafe extern "C" fn(Handle, Handle, *const KernelNodeParams) -> ResultCode => "hipGraphExecKernelNodeSetParams",
        graph_add_memcpy_node_1d: unsafe extern "C" fn(*mut Handle, Handle, *const Handle, usize, *mut c_void, *const c_void, usize, c_int) -> ResultCode => "hipGraphAddMemcpyNode1D",
        graph_exec_memcpy_node_set_params_1d: unsafe extern "C" fn(Handle, Handle, *mut c_void, *const c_void, usize, c_int) -> ResultCode => "hipGraphExecMemcpyNodeSetParams1D",
        graph_add_event_record_node: unsafe extern "C" fn(*mut Handle, Handle, *const Handle, usize, Handle) -> ResultCode => "hipGraphAddEventRecordNode",
        graph_exec_event_record_node_set_event: unsafe extern "C" fn(Handle, Handle, Handle) -> ResultCode => "hipGraphExecEventRecordNodeSetEvent",
        graph_node_set_enabled: unsafe extern "C" fn(Handle, Handle, c_uint) -> ResultCode => "hipGraphNodeSetEnabled",
        graph_upload: unsafe extern "C" fn(Handle, Handle) -> ResultCode => "hipGraphUpload",
        graph_add_dependencies: unsafe extern "C" fn(Handle, *const Handle, *const Handle, usize) -> ResultCode => "hipGraphAddDependencies",
        memory_advise: unsafe extern "C" fn(*const c_void, usize, c_int, c_int) -> ResultCode => "hipMemAdvise",
        memory_granularity: unsafe extern "C" fn(*mut usize, *const AllocationProperties, c_uint) -> ResultCode => "hipMemGetAllocationGranularity",
        address_reserve: unsafe extern "C" fn(*mut u64, usize, usize, u64, u64) -> ResultCode => "hipMemAddressReserve",
        address_free: unsafe extern "C" fn(*mut c_void, usize) -> ResultCode => "hipMemAddressFree",
        physical_create: unsafe extern "C" fn(*mut u64, usize, *const AllocationProperties, u64) -> ResultCode => "hipMemCreate",
        physical_release: unsafe extern "C" fn(u64) -> ResultCode => "hipMemRelease",
        map: unsafe extern "C" fn(*mut c_void, usize, usize, u64, u64) -> ResultCode => "hipMemMap",
        unmap: unsafe extern "C" fn(*mut c_void, usize) -> ResultCode => "hipMemUnmap",
        set_access: unsafe extern "C" fn(*mut c_void, usize, *const AccessDescription, usize) -> ResultCode => "hipMemSetAccess",
    }
}

unsafe impl Send for Driver {}
unsafe impl Sync for Driver {}

static DRIVER: OnceLock<Result<Arc<Driver>, String>> = OnceLock::new();

impl Driver {
    pub fn load() -> Result<Arc<Self>, String> {
        DRIVER
            .get_or_init(|| Self::load_library().map(Arc::new))
            .clone()
    }

    pub fn check(&self, result: ResultCode, operation: &'static str) -> Result<(), DriverError> {
        if result == 0 {
            return Ok(());
        }
        let description = unsafe {
            let text = (self.error_string)(result);
            if !text.is_null() {
                CStr::from_ptr(text).to_string_lossy().into_owned()
            } else {
                "unknown HIP error".into()
            }
        };
        Err(DriverError {
            operation,
            code: result,
            description,
        })
    }

    pub fn primary_context_active(&self, ordinal: c_int) -> Result<bool, DriverError> {
        let (mut flags, mut active) = (0, 0);
        unsafe {
            self.check(
                (self.primary_context_state)(ordinal, &mut flags, &mut active),
                "primary context state",
            )?;
        }
        Ok(active != 0)
    }

    /// `hipDriverGetVersion` (encoded as `major * 10_000_000 + minor * 100_000 + patch`).
    pub fn version(&self) -> Result<i32, DriverError> {
        let mut version = 0;
        unsafe {
            self.check((self.driver_version)(&mut version), "driver version")?;
        }
        Ok(version)
    }

    /// `hipRuntimeGetVersion`.
    #[allow(dead_code)]
    pub fn runtime_version(&self) -> Result<i32, DriverError> {
        let mut version = 0;
        unsafe {
            self.check((self.runtime_version)(&mut version), "runtime version")?;
        }
        Ok(version)
    }

    /// One `hipDeviceGetAttribute` query.
    pub fn attribute(&self, key: c_int, device: c_int) -> Result<i32, DriverError> {
        let mut value = 0;
        unsafe {
            self.check(
                (self.device_attribute)(&mut value, key, device),
                "device attribute",
            )?;
        }
        Ok(value)
    }

    /// Read `gcnArchName` (e.g. `"gfx1201"`) from `hipGetDevicePropertiesR0600`.
    pub fn gcn_arch_name(&self, ordinal: c_int) -> Result<String, DriverError> {
        if let Some(get_props) = self.device_properties_r0600 {
            let mut raw = vec![0u8; HIP_DEVICE_PROP_R0600_BYTES];
            unsafe {
                self.check(
                    get_props(raw.as_mut_ptr().cast(), ordinal),
                    "device properties R0600",
                )?;
            }
            let slice =
                &raw[HIP_DEVICE_PROP_GCN_ARCH_OFFSET..HIP_DEVICE_PROP_GCN_ARCH_OFFSET + HIP_DEVICE_PROP_GCN_ARCH_LEN];
            let end = slice.iter().position(|&b| b == 0).unwrap_or(slice.len());
            let name = String::from_utf8_lossy(&slice[..end]).into_owned();
            if !name.is_empty() {
                return Ok(name);
            }
        }
        // Fallback: synthesize from major/minor attributes (23 = major, 61 = minor).
        let major = self.attribute(23, ordinal)?;
        let minor = self.attribute(61, ordinal)?;
        Ok(format!("gfx{major}{minor:x}"))
    }

    pub fn can_access_peer(&self, device: c_int, peer: c_int) -> Result<bool, DriverError> {
        let mut can_access = 0;
        unsafe {
            self.check(
                (self.device_can_access_peer)(&mut can_access, device, peer),
                "peer access query",
            )?;
        }
        Ok(can_access != 0)
    }

    pub fn p2p_attribute(
        &self,
        attrib: c_int,
        src: c_int,
        dst: c_int,
    ) -> Result<Option<i32>, DriverError> {
        let Some(query) = self.device_get_p2p_attribute else {
            return Ok(None);
        };
        let mut value = 0;
        unsafe {
            self.check(query(&mut value, attrib, src, dst), "P2P attribute query")?;
        }
        Ok(Some(value))
    }
}

/// One failed HIP driver/runtime call.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DriverError {
    pub operation: &'static str,
    pub code: i32,
    pub description: String,
}

impl DriverError {
    /// HIP result codes indicating device or context loss.
    pub fn is_device_loss(&self) -> bool {
        matches!(
            self.code,
            4 | 46 | 214 | 700 | 702 | 710 | 714 | 715 | 716 | 717 | 718 | 719
        )
    }

    /// HIP result codes indicating transient resource unavailability.
    pub fn is_busy(&self) -> bool {
        matches!(self.code, 2 | 46)
    }
}

impl fmt::Display for DriverError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "HIP {}: {} ({})", self.operation, self.description, self.code)
    }
}

impl std::error::Error for DriverError {}

struct SmallTransferStaging {
    ptr: *mut u8,
    len: usize,
}

unsafe impl Send for SmallTransferStaging {}

pub(crate) struct ContextInner {
    pub driver: Arc<Driver>,
    raw: Handle,
    ordinal: c_int,
    transfer: Handle,
    blocking_events: Mutex<Vec<Handle>>,
    small_transfer_staging: Mutex<Option<SmallTransferStaging>>,
    pub(crate) driver_memory: OnceLock<Arc<seismic_native_target::process::DriverMemory>>,
    own_entry: OnceLock<Arc<dyn Entry>>,
    stack: Arc<StackGrowth>,
    stack_limit: std::sync::atomic::AtomicUsize,
    #[cfg(test)]
    #[allow(dead_code)]
    limit_calls: std::sync::atomic::AtomicUsize,
    stack_charges: Mutex<(u64, Vec<Charge>)>,
    graph_charge: Mutex<(u64, Option<Charge>)>,
    registered_host_bytes: std::sync::atomic::AtomicU64,
}

pub(crate) struct Context(ScopedDrop<ContextInner>);

impl std::ops::Deref for Context {
    type Target = ContextInner;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

impl std::ops::DerefMut for Context {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.0
    }
}

unsafe impl Send for Context {}
unsafe impl Sync for Context {}

impl Context {
    /// Retain ordinal `ordinal`'s primary context.
    pub fn retain(driver: Arc<Driver>, ordinal: c_int) -> Result<Arc<Self>, DriverError> {
        let mut raw = std::ptr::null_mut();
        unsafe {
            driver.check(
                (driver.primary_context_retain)(&mut raw, ordinal),
                "primary context retain",
            )?;
        }
        let mut context = Self(ScopedDrop::new(ContextInner {
            driver,
            raw,
            ordinal,
            transfer: std::ptr::null_mut(),
            blocking_events: Mutex::new(Vec::new()),
            small_transfer_staging: Mutex::new(None),
            driver_memory: OnceLock::new(),
            own_entry: OnceLock::new(),
            stack: stack_growth(ordinal),
            stack_limit: std::sync::atomic::AtomicUsize::new(0),
            #[cfg(test)]
            limit_calls: std::sync::atomic::AtomicUsize::new(0),
            stack_charges: Mutex::new((0, Vec::new())),
            graph_charge: Mutex::new((0, None)),
            registered_host_bytes: std::sync::atomic::AtomicU64::new(0),
        }));
        context.transfer = {
            let _current = context.enter()?;
            let mut stream = std::ptr::null_mut();
            unsafe {
                context.driver.check(
                    (context.driver.stream_create)(&mut stream, HIP_STREAM_NON_BLOCKING),
                    "transfer stream creation",
                )?;
            }
            let mut events = Vec::with_capacity(2);
            for _ in 0..2 {
                let mut event = std::ptr::null_mut();
                if unsafe {
                    (context.driver.event_create)(
                        &mut event,
                        EVENT_BLOCKING_SYNC | EVENT_DISABLE_TIMING,
                    )
                } == 0
                    && !event.is_null()
                {
                    events.push(event);
                }
            }
            *context
                .blocking_events
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = events;
            let mut staging_ptr = std::ptr::null_mut();
            let staging = if unsafe {
                (context.driver.allocate_host)(&mut staging_ptr, SMALL_TRANSFER_STAGING_BYTES)
            } == 0
                && !staging_ptr.is_null()
            {
                Some(SmallTransferStaging {
                    ptr: staging_ptr.cast::<u8>(),
                    len: SMALL_TRANSFER_STAGING_BYTES,
                })
            } else {
                None
            };
            *context
                .small_transfer_staging
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner) = staging;
            stream
        };
        context.raise_stack(RESERVED_STACK_BYTES)?;
        Ok(Arc::new(context))
    }

    fn acquire_blocking_event(&self, what: &'static str) -> Result<Handle, DriverError> {
        if let Some(event) = self
            .blocking_events
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .pop()
        {
            return Ok(event);
        }
        let mut event = std::ptr::null_mut();
        unsafe {
            self.driver.check(
                (self.driver.event_create)(
                    &mut event,
                    EVENT_BLOCKING_SYNC | EVENT_DISABLE_TIMING,
                ),
                what,
            )?;
        }
        Ok(event)
    }

    fn release_blocking_event(&self, event: Handle) {
        if !event.is_null() {
            self.blocking_events
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .push(event);
        }
    }

    pub(crate) fn synchronize(&self, stream: Handle, what: &'static str) -> Result<(), DriverError> {
        let _current = self.enter()?;
        let event = self.acquire_blocking_event(what)?;
        let waited = self
            .driver
            .check(unsafe { self.enqueue().event_record(event, stream) }, what)
            .and_then(|()| {
                self.driver
                    .check(unsafe { (self.driver.event_synchronize)(event) }, what)
            });
        self.release_blocking_event(event);
        waited
    }

    pub(crate) fn enqueue(&self) -> &crate::enqueue::Enqueue {
        &self.driver.enqueue
    }

    pub(crate) fn record_registered_host_bytes(&self, bytes: u64) {
        self.registered_host_bytes
            .fetch_add(bytes, AtomicOrdering::Relaxed);
    }

    pub(crate) fn release_registered_host_bytes(&self, bytes: u64) {
        self.registered_host_bytes
            .fetch_sub(bytes, AtomicOrdering::Relaxed);
    }

    pub(crate) fn registered_host_bytes(&self) -> u64 {
        self.registered_host_bytes.load(AtomicOrdering::Relaxed)
    }

    fn raise_stack(&self, bytes: usize) -> Result<u64, DriverError> {
        if self.stack_limit.load(std::sync::atomic::Ordering::Acquire) >= bytes {
            return Ok(0);
        }
        let driver = &self.driver;
        let mut limit = 0usize;
        {
            let _current = self.enter()?;
            #[cfg(test)]
            self.limit_calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            unsafe {
                driver.check(
                    (driver.device_get_limit)(&mut limit, HIP_LIMIT_STACK_SIZE),
                    "stack limit query",
                )?;
            }
        }
        self.stack_limit
            .fetch_max(limit, std::sync::atomic::Ordering::AcqRel);
        if limit >= bytes {
            return Ok(0);
        }
        let (raised, taken) = self.taken_by(|| {
            if self.stack_limit.load(std::sync::atomic::Ordering::Acquire) >= bytes {
                return Ok(false);
            }
            #[cfg(test)]
            self.limit_calls
                .fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            unsafe {
                driver.check(
                    (driver.device_set_limit)(HIP_LIMIT_STACK_SIZE, bytes),
                    "stack limit raise",
                )?;
            }
            self.stack_limit
                .fetch_max(bytes, std::sync::atomic::Ordering::AcqRel);
            Ok(true)
        })?;
        Ok(if raised { taken } else { 0 })
    }

    fn taken_by<T>(
        &self,
        work: impl FnOnce() -> Result<T, DriverError>,
    ) -> Result<(T, u64), DriverError> {
        let _measuring = self.changing_memory();
        let _current = self.enter()?;
        let driver = &self.driver;
        let free = || {
            let (mut free, mut total) = (0usize, 0usize);
            unsafe {
                driver
                    .check((driver.memory_info)(&mut free, &mut total), "memory info")
                    .map(|()| free as u64)
            }
        };
        let before = free()?;
        let done = work()?;
        Ok((done, before.saturating_sub(free()?)))
    }

    pub(crate) fn changing_memory(&self) -> ChangingMemoryGuard<'_> {
        self.stack.changing_memory()
    }

    pub(crate) fn try_changing_memory(&self) -> Option<ChangingMemoryGuard<'_>> {
        self.stack.try_changing_memory()
    }

    pub(crate) fn begin_host_gated_flight(&self) -> HostGatedFlightGuard {
        StackGrowth::begin_host_gated_flight(&self.stack)
    }

    pub(crate) fn has_changing_memory_pending(&self) -> bool {
        self.stack.has_changing_memory_pending()
    }

    pub(crate) fn wait_for_changing_memory(&self) {
        self.stack.wait_for_changing_memory();
    }

    pub(crate) fn has_active_host_gated_flight(&self) -> bool {
        let gate = &self.stack.memory_gate;
        if gate.active_host_gated.load(AtomicOrdering::Acquire) == 0 {
            return false;
        }
        let retired = if let Ok(mut state) = gate.state.try_lock() {
            gate.prune_deferred_locked(&mut state)
        } else {
            Vec::new()
        };
        drop(retired);
        gate.active_host_gated.load(AtomicOrdering::Acquire) > 0
    }

    pub(crate) fn charge_own_to(&self, entry: Arc<dyn Entry>) {
        let change = entry.change();
        let mut charges = self.stack_charges();
        charges
            .1
            .push(Charge::took(&change, &entry, self.stack.bytes(), Wiring::Pageable));
        assert!(
            self.own_entry.set(entry).is_ok(),
            "a context's driver memory is charged to one entry, at its device's opening"
        );
    }

    fn stack_charges(&self) -> std::sync::MutexGuard<'_, (u64, Vec<Charge>)> {
        self.stack_charges
            .lock()
            .expect("the stack charge lock is never poisoned")
    }

    pub(crate) fn reserve_function_stack(
        &self,
        name: &str,
        function: Handle,
    ) -> Result<(), DriverError> {
        let mut local = 0;
        {
            let _current = self.enter()?;
            unsafe {
                self.driver.check(
                    (self.driver.function_attribute)(&mut local, LOCAL_SIZE_BYTES, function),
                    "native function attribute",
                )?;
            }
        }
        let change = self.own_entry.get().map(|entry| (entry, entry.change()));
        let taken = self.raise_stack(usize::try_from(local).unwrap_or(0))?;
        if taken > 0 {
            self.stack.grew(taken);
            let mut stack = self.stack_charges();
            if let Some(memory) = self.driver_memory.get() {
                memory.allocated(taken);
                stack.0 = stack.0.saturating_add(taken);
            }
            if let Some((entry, change)) = &change {
                stack
                    .1
                    .push(Charge::took(change, entry, taken, Wiring::Pageable));
            }
        }
        if local > 1024 || taken > 0 {
            tracing::info!(
                kernel = name,
                local_bytes = local,
                taken_bytes = taken,
                stack_limit = self.stack_limit.load(std::sync::atomic::Ordering::Acquire),
                "HIP kernel local stack reservation"
            );
        }
        Ok(())
    }

    pub(crate) fn grow_graph_charge(
        &self,
        change: &Change,
        entry: &Arc<dyn Entry>,
        peak_bytes: u64,
    ) {
        let mut guard = self
            .graph_charge
            .lock()
            .expect("the graph charge lock is never poisoned");
        if peak_bytes <= guard.0 {
            return;
        }
        let delta = peak_bytes - guard.0;
        guard.0 = peak_bytes;
        let next = Charge::took(change, entry, peak_bytes, Wiring::Pageable);
        drop(guard.1.replace(next));
        self.driver_allocated(delta);
        if delta >= (32 << 20) {
            tracing::info!(delta_bytes = delta, peak_bytes, "HIP context graph pool charge grew");
        }
    }

    pub fn ordinal(&self) -> c_int {
        self.ordinal
    }

    pub(crate) fn raw(&self) -> Handle {
        self.raw
    }

    pub(crate) fn driver_allocated(&self, bytes: u64) {
        if let Some(memory) = self.driver_memory.get() {
            memory.allocated(bytes);
        }
    }

    pub(crate) fn driver_freed(&self, bytes: u64) {
        if let Some(memory) = self.driver_memory.get() {
            memory.freed(bytes);
        }
    }
}

impl ContextInner {
    pub fn enter(&self) -> Result<Current<'_>, DriverError> {
        let mut previous = std::ptr::null_mut();
        unsafe {
            self.driver.check(
                (self.driver.context_get)(&mut previous),
                "current context query",
            )?;
            let switched = previous != self.raw;
            if switched {
                self.driver
                    .check((self.driver.context_set)(self.raw), "set current context")?;
            }
            Ok(Current {
                driver: &self.driver,
                previous,
                switched,
            })
        }
    }
}

impl DropInChange for ContextInner {
    fn drop_entry(&self) -> Option<&Arc<dyn Entry>> {
        self.own_entry.get()
    }

    fn before_drop(&mut self) {
        let blocking_events = std::mem::take(
            &mut *self
                .blocking_events
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner),
        );
        let small_transfer_staging = self
            .small_transfer_staging
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .take();
        if !self.transfer.is_null()
            || !blocking_events.is_empty()
            || small_transfer_staging.is_some()
        {
            if let Ok(_current) = self.enter() {
                for event in blocking_events {
                    if !event.is_null() {
                        unsafe {
                            (self.driver.event_destroy)(event);
                        }
                    }
                }
                if !self.transfer.is_null() {
                    unsafe {
                        (self.driver.stream_destroy)(self.transfer);
                    }
                }
                if let Some(staging) = small_transfer_staging {
                    unsafe {
                        (self.driver.free_host)(staging.ptr.cast());
                    }
                }
            }
        }
        unsafe {
            (self.driver.primary_context_release)(self.ordinal);
        }
        let stack_bytes = {
            let mut guard = self
                .stack_charges
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            std::mem::replace(&mut guard.0, 0)
        };
        let graph_peak = {
            let mut guard = self
                .graph_charge
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            std::mem::replace(&mut guard.0, 0)
        };
        let retained = stack_bytes.saturating_add(graph_peak);
        if retained > 0 {
            if let Some(memory) = self.driver_memory.get() {
                memory.freed(retained);
            }
        }
    }
}

/// `hipLimitStackSize`.
const HIP_LIMIT_STACK_SIZE: c_int = 0;
/// `HIP_FUNC_ATTRIBUTE_LOCAL_SIZE_BYTES`.
const LOCAL_SIZE_BYTES: c_int = 3;
pub(crate) const RESERVED_STACK_BYTES: usize = 1024;

#[derive(Default)]
pub(crate) struct StackGrowth {
    bytes: std::sync::atomic::AtomicU64,
    memory_gate: MemoryGate,
}

impl StackGrowth {
    fn grew(&self, bytes: u64) {
        self.bytes
            .fetch_add(bytes, std::sync::atomic::Ordering::Relaxed);
    }

    pub(crate) fn bytes(&self) -> u64 {
        self.bytes.load(std::sync::atomic::Ordering::Relaxed)
    }

    fn changing_memory(&self) -> ChangingMemoryGuard<'_> {
        let gate = &self.memory_gate;
        let mut state = gate
            .state
            .lock()
            .expect("a device's driver memory gate lock is never poisoned");
        state.changing_memory_waiting += 1;
        gate.sync_pending_locked(&state);
        loop {
            let retired = gate.prune_deferred_locked(&mut state);
            if !retired.is_empty() {
                drop(state);
                drop(retired);
                state = gate
                    .state
                    .lock()
                    .expect("a device's driver memory gate lock is never poisoned");
                continue;
            }
            if !state.changing_memory_active && state.active_host_gated == 0 {
                break;
            }
            if state.active_host_gated > 0 && !state.deferred_flights.is_empty() {
                let (guard, _) = gate
                    .changed
                    .wait_timeout(state, Duration::from_micros(200))
                    .expect("a device's driver memory gate lock is never poisoned");
                state = guard;
            } else {
                state = gate
                    .changed
                    .wait(state)
                    .expect("a device's driver memory gate lock is never poisoned");
            }
        }
        state.changing_memory_waiting -= 1;
        state.changing_memory_active = true;
        gate.sync_pending_locked(&state);
        drop(state);
        ChangingMemoryGuard { gate }
    }

    fn try_changing_memory(&self) -> Option<ChangingMemoryGuard<'_>> {
        let gate = &self.memory_gate;
        let mut state = gate
            .state
            .lock()
            .expect("a device's driver memory gate lock is never poisoned");
        let retired = gate.prune_deferred_locked(&mut state);
        if !retired.is_empty() {
            drop(state);
            drop(retired);
            state = gate
                .state
                .lock()
                .expect("a device's driver memory gate lock is never poisoned");
        }
        if state.changing_memory_active || state.active_host_gated > 0 {
            return None;
        }
        state.changing_memory_active = true;
        gate.sync_pending_locked(&state);
        drop(state);
        Some(ChangingMemoryGuard { gate })
    }

    fn has_changing_memory_pending(&self) -> bool {
        self.memory_gate
            .changing_memory_pending
            .load(AtomicOrdering::Acquire)
            > 0
    }

    fn wait_for_changing_memory(&self) {
        let gate = &self.memory_gate;
        if gate.changing_memory_pending.load(AtomicOrdering::Acquire) == 0 {
            return;
        }
        let mut state = gate
            .state
            .lock()
            .expect("a device's driver memory gate lock is never poisoned");
        while state.changing_memory_active || state.changing_memory_waiting > 0 {
            let pruned = gate.prune_deferred_locked(&mut state);
            if !pruned.is_empty() {
                drop(state);
                drop(pruned);
                state = gate
                    .state
                    .lock()
                    .expect("a device's driver memory gate lock is never poisoned");
                continue;
            }
            state = gate
                .changed
                .wait(state)
                .expect("a device's driver memory gate lock is never poisoned");
        }
    }

    fn begin_host_gated_flight(self: &Arc<Self>) -> HostGatedFlightGuard {
        let gate = &self.memory_gate;
        let mut state = gate
            .state
            .lock()
            .expect("a device's driver memory gate lock is never poisoned");
        loop {
            let pruned = gate.prune_deferred_locked(&mut state);
            if !pruned.is_empty() {
                drop(state);
                drop(pruned);
                state = gate
                    .state
                    .lock()
                    .expect("a device's driver memory gate lock is never poisoned");
                continue;
            }
            if !state.changing_memory_active
                && (state.changing_memory_waiting == 0 || state.active_host_gated > 0)
            {
                break;
            }
            state = gate
                .changed
                .wait(state)
                .expect("a device's driver memory gate lock is never poisoned");
        }
        state.active_host_gated += 1;
        gate.active_host_gated
            .store(state.active_host_gated, AtomicOrdering::Release);
        drop(state);
        HostGatedFlightGuard {
            stack: Arc::clone(self),
            released: false,
        }
    }
}

pub(crate) fn stack_growth(ordinal: c_int) -> Arc<StackGrowth> {
    static GROWTH: OnceLock<Mutex<std::collections::HashMap<c_int, Arc<StackGrowth>>>> =
        OnceLock::new();
    GROWTH
        .get_or_init(Default::default)
        .lock()
        .expect("the stack growth registry lock is never poisoned")
        .entry(ordinal)
        .or_default()
        .clone()
}

/// `hipStreamNonBlocking`.
const HIP_STREAM_NON_BLOCKING: c_uint = 0x1;
/// `hipErrorNotReady`.
pub(crate) const NOT_READY: c_int = 600;

pub(crate) struct Stream {
    raw: Handle,
    context: Arc<Context>,
}

unsafe impl Send for Stream {}
unsafe impl Sync for Stream {}

impl Stream {
    pub fn new(context: &Arc<Context>) -> Result<Arc<Self>, DriverError> {
        let _current = context.enter()?;
        let mut raw = std::ptr::null_mut();
        unsafe {
            context.driver.check(
                (context.driver.stream_create)(&mut raw, HIP_STREAM_NON_BLOCKING),
                "stream creation",
            )?;
        }
        Ok(Arc::new(Self {
            raw,
            context: context.clone(),
        }))
    }

    pub fn new_high_priority(context: &Arc<Context>) -> Result<Arc<Self>, DriverError> {
        let (Some(get_range), Some(create_prio)) = (
            context.driver.device_get_stream_priority_range,
            context.driver.stream_create_with_priority,
        ) else {
            return Self::new(context);
        };
        let _current = context.enter()?;
        let mut least: c_int = 0;
        let mut greatest: c_int = 0;
        unsafe {
            context.driver.check(
                get_range(&mut least, &mut greatest),
                "stream priority range query",
            )?;
        }
        let mut raw = std::ptr::null_mut();
        unsafe {
            context.driver.check(
                create_prio(&mut raw, HIP_STREAM_NON_BLOCKING, greatest),
                "high-priority stream creation",
            )?;
        }
        Ok(Arc::new(Self {
            raw,
            context: context.clone(),
        }))
    }

    pub fn raw(&self) -> Handle {
        self.raw
    }

    pub fn context(&self) -> &Arc<Context> {
        &self.context
    }

    pub fn synchronize(&self) -> Result<(), DriverError> {
        self.context.synchronize(self.raw, "stream synchronization")
    }

    pub fn synchronize_direct(&self) -> Result<(), DriverError> {
        let _current = self.context.enter()?;
        unsafe {
            self.context.driver.check(
                (self.context.driver.stream_synchronize)(self.raw),
                "stream synchronization",
            )
        }
    }

    pub fn query(&self) -> Result<bool, DriverError> {
        let _current = self.context.enter()?;
        let status = unsafe { (self.context.driver.stream_query)(self.raw) };
        match classify_query_status(status) {
            Ok(done) => Ok(done),
            Err(code) => self.context.driver.check(code, "stream query").map(|()| true),
        }
    }

    #[inline]
    pub(crate) fn flush_submission(&self) -> Result<(), DriverError> {
        #[cfg(target_os = "windows")]
        {
            self.query().map(|_| ())
        }
        #[cfg(not(target_os = "windows"))]
        {
            Ok(())
        }
    }
}

fn classify_query_status(status: ResultCode) -> Result<bool, ResultCode> {
    if status == 0 {
        Ok(true)
    } else if status == NOT_READY {
        Ok(false)
    } else {
        Err(status)
    }
}

impl Drop for Stream {
    fn drop(&mut self) {
        if let Ok(_current) = self.context.enter() {
            unsafe {
                (self.context.driver.stream_destroy)(self.raw);
            }
        }
    }
}

pub struct Event {
    raw: Handle,
    context: Arc<Context>,
}

unsafe impl Send for Event {}
unsafe impl Sync for Event {}

/// `hipEventBlockingSync`.
const EVENT_BLOCKING_SYNC: c_uint = 0x1;
/// `hipEventDisableTiming`.
const EVENT_DISABLE_TIMING: c_uint = 0x2;

impl Event {
    pub fn new(context: &Arc<Context>) -> Result<Self, DriverError> {
        Self::with_flags(context, EVENT_BLOCKING_SYNC)
    }

    pub fn stamp(context: &Arc<Context>) -> Result<Self, DriverError> {
        Self::with_flags(context, 0)
    }

    pub(crate) fn sync_only(context: &Arc<Context>) -> Result<Self, DriverError> {
        Self::with_flags(context, EVENT_DISABLE_TIMING)
    }

    pub(crate) fn blocking_sync_only(context: &Arc<Context>) -> Result<Self, DriverError> {
        Self::with_flags(context, EVENT_BLOCKING_SYNC | EVENT_DISABLE_TIMING)
    }

    fn with_flags(context: &Arc<Context>, flags: c_uint) -> Result<Self, DriverError> {
        let _current = context.enter()?;
        let mut raw = std::ptr::null_mut();
        unsafe {
            context
                .driver
                .check((context.driver.event_create)(&mut raw, flags), "event creation")?;
        }
        Ok(Self {
            raw,
            context: context.clone(),
        })
    }

    pub(crate) fn raw(&self) -> Handle {
        self.raw
    }

    pub(crate) fn context(&self) -> &Arc<Context> {
        &self.context
    }

    pub fn record(&self, stream: &Stream) -> Result<(), DriverError> {
        assert!(
            Arc::ptr_eq(&self.context, stream.context()),
            "Event::record precondition: event and stream belong to one opened HIP context"
        );
        let _current = self.context.enter()?;
        let status = unsafe { self.context.enqueue().event_record(self.raw, stream.raw()) };
        self.context.driver.check(status, "event record")
    }

    pub fn synchronize(&self) -> Result<(), DriverError> {
        let _current = self.context.enter()?;
        unsafe {
            self.context.driver.check(
                (self.context.driver.event_synchronize)(self.raw),
                "event synchronization",
            )
        }
    }

    pub fn query(&self) -> Result<bool, DriverError> {
        let _current = self.context.enter()?;
        let status = unsafe { (self.context.driver.event_query)(self.raw) };
        match classify_query_status(status) {
            Ok(done) => Ok(done),
            Err(code) => self.context.driver.check(code, "event query").map(|()| true),
        }
    }

    pub fn elapsed_ns(start: &Self, end: &Self) -> Result<f64, DriverError> {
        assert!(
            Arc::ptr_eq(&start.context, &end.context),
            "Event::elapsed_ns precondition: events belong to one opened HIP context"
        );
        let _current = start.context.enter()?;
        let mut milliseconds = 0.0f32;
        unsafe {
            start.context.driver.check(
                (start.context.driver.event_elapsed_time)(&mut milliseconds, start.raw, end.raw),
                "event elapsed time",
            )?;
        }
        Ok(f64::from(milliseconds) * 1_000_000.0)
    }
}

impl Drop for Event {
    fn drop(&mut self) {
        if let Ok(_current) = self.context.enter() {
            unsafe {
                (self.context.driver.event_destroy)(self.raw);
            }
        }
    }
}

pub(crate) struct Current<'a> {
    driver: &'a Driver,
    previous: Handle,
    switched: bool,
}

impl Drop for Current<'_> {
    fn drop(&mut self) {
        if self.switched {
            unsafe {
                (self.driver.context_set)(self.previous);
            }
        }
    }
}

/// One device memory allocation (`hipMalloc`).
pub(crate) struct Allocation {
    pub pointer: u64,
    pub bytes: usize,
    pub context: Arc<Context>,
}

unsafe impl Send for Allocation {}
unsafe impl Sync for Allocation {}

impl Allocation {
    pub fn new(context: &Arc<Context>, bytes: usize) -> Result<Self, DriverError> {
        let _current = context.enter()?;
        let mut pointer = 0;
        unsafe {
            let _changing = context.changing_memory();
            context
                .driver
                .check((context.driver.allocate)(&mut pointer, bytes.max(1)), "allocation")?;
        }
        context.driver_allocated(bytes.max(1) as u64);
        Ok(Self {
            pointer,
            bytes,
            context: context.clone(),
        })
    }

    pub fn download_at(&self, offset: usize, bytes: &mut [u8]) -> Result<(), DriverError> {
        assert!(
            offset
                .checked_add(bytes.len())
                .is_some_and(|end| end <= self.bytes),
            "Allocation::download_at precondition: [{offset}, {offset}+{}) exceeds {} bytes",
            bytes.len(),
            self.bytes
        );
        download(&self.context, self.pointer + offset as u64, bytes)
    }
}

impl Drop for Allocation {
    fn drop(&mut self) {
        if let Ok(_current) = self.context.enter() {
            unsafe {
                let _changing = self.context.changing_memory();
                (self.context.driver.free)(self.pointer as *mut c_void);
            }
            self.context.driver_freed(self.bytes.max(1) as u64);
        }
    }
}

/// `hipMemLocation`.
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct MemoryLocation {
    kind: c_uint,
    id: c_int,
}

impl MemoryLocation {
    fn device(ordinal: c_int) -> Self {
        // hipMemLocationTypeDevice = 1
        Self { kind: 1, id: ordinal }
    }

    fn host_numa(node: c_int) -> Self {
        // hipMemLocationTypeHostNuma = 3
        Self { kind: 3, id: node }
    }

    fn host_for_device(driver: &Driver, ordinal: c_int) -> Result<Self, DriverError> {
        // hipDeviceAttributeHostNumaId = 92
        const HOST_NUMA_ID: c_int = 92;
        Ok(Self::host_numa(driver.attribute(HOST_NUMA_ID, ordinal)?.max(0)))
    }
}

/// `hipMemAccessDesc`.
#[repr(C)]
pub(crate) struct AccessDescription {
    location: MemoryLocation,
    flags: c_uint,
}

#[cfg(target_pointer_width = "64")]
const _: () = assert!(size_of::<AccessDescription>() == 12);

/// `hipMemAllocationProp` (verified 32 bytes on ROCm 10.2).
#[repr(C)]
pub(crate) struct AllocationProperties {
    kind: c_uint,
    requested_handle_types: c_uint,
    location: MemoryLocation,
    win32_metadata: *mut c_void,
    compression: c_uchar,
    rdma_capable: c_uchar,
    usage: u16,
    reserved: [c_uchar; 4],
}

#[cfg(target_pointer_width = "64")]
const _: () = assert!(size_of::<AllocationProperties>() == 32);

impl AllocationProperties {
    fn at(location: MemoryLocation) -> Self {
        Self {
            // hipMemAllocationTypePinned = 1
            kind: 1,
            requested_handle_types: 0,
            location,
            win32_metadata: std::ptr::null_mut(),
            compression: 0,
            rdma_capable: 0,
            usage: 0,
            reserved: [0; 4],
        }
    }
}

fn memory_management_symbol<F: Copy>(symbol: Option<F>) -> Result<F, DriverError> {
    symbol.ok_or(DriverError {
        operation: "allocation granularity",
        code: 0,
        description: "the HIP runtime lacks virtual memory management symbols".into(),
    })
}

pub(crate) fn allocation_granularity(context: &Context) -> Result<u64, DriverError> {
    device_granularity(&context.driver, context.ordinal())
}

pub(crate) fn device_granularity(driver: &Driver, ordinal: c_int) -> Result<u64, DriverError> {
    device_memory_granularity(virtual_memory(driver, ordinal)?, || {
        granularity(driver, MemoryLocation::device(ordinal))
    })
}

const LINEAR_PAGE: u64 = 2 << 20;

fn device_memory_granularity(
    virtual_memory: bool,
    query: impl FnOnce() -> Result<u64, DriverError>,
) -> Result<u64, DriverError> {
    let queried = if virtual_memory { Some(query()?) } else { None };
    Ok(seismic_topology::resolve(
        &[("hipMemGetAllocationGranularity", &|| queried)],
        "default",
        || LINEAR_PAGE,
    )
    .0)
}

/// `hipDeviceAttributeVirtualMemoryManagementSupported` = 89.
fn virtual_memory(driver: &Driver, ordinal: c_int) -> Result<bool, DriverError> {
    const VIRTUAL_MEMORY_MANAGEMENT: c_int = 89;
    Ok(driver
        .attribute(VIRTUAL_MEMORY_MANAGEMENT, ordinal)
        .unwrap_or(0)
        != 0
        && driver.memory_granularity.is_some())
}

/// `hipDeviceAttributeManagedMemory` = 24.
const MANAGED_MEMORY: c_int = 24;
/// `hipDeviceAttributeConcurrentManagedAccess` = 9.
const CONCURRENT_MANAGED_ACCESS: c_int = 9;
/// `hipMemAttachGlobal` = 1.
const MEM_ATTACH_GLOBAL: c_uint = 1;
/// `hipMemAdviseSetPreferredLocation` = 3.
const MEM_ADVISE_SET_PREFERRED_LOCATION: c_int = 3;
/// `hipMemAdviseSetAccessedBy` = 5.
const MEM_ADVISE_SET_ACCESSED_BY: c_int = 5;
/// `hipErrorNotSupported` = 801.
const NOT_SUPPORTED: c_int = 801;

pub(crate) fn can_alloc_managed(context: &Context) -> Result<bool, DriverError> {
    let driver = &context.driver;
    let ordinal = context.ordinal();
    Ok(driver.attribute(MANAGED_MEMORY, ordinal)? != 0
        && driver.attribute(CONCURRENT_MANAGED_ACCESS, ordinal)? != 0)
}

pub(crate) struct ManagedBlock(Backed<Managed>);

impl std::ops::Deref for ManagedBlock {
    type Target = Managed;
    fn deref(&self) -> &Managed {
        &self.0
    }
}

pub(crate) struct Managed {
    base: u64,
    bytes: usize,
    context: Arc<Context>,
}

unsafe impl Send for Managed {}
unsafe impl Sync for Managed {}

impl ManagedBlock {
    pub fn new(
        context: &Arc<Context>,
        entry: &Arc<dyn Entry>,
        bytes: u64,
    ) -> Result<Self, seismic_compiler::errors::ExecutionError> {
        use seismic_compiler::errors::{ExecutionError, RefusalReading};
        let failed = |error: DriverError| {
            crate::executor::allocation_error(bytes, || RefusalReading::Host)(error)
        };
        let whole = bytes
            .max(1)
            .checked_next_multiple_of(4096)
            .ok_or_else(|| ExecutionError::AllocationFailed("HIP managed block size overflows".into()))?;
        let whole_usize = usize::try_from(whole).map_err(|_| {
            ExecutionError::AllocationFailed("HIP managed block exceeds host address space".into())
        })?;
        Backed::take(entry, whole, Wiring::Pageable, |_| {
            let driver = &context.driver;
            let managed = {
                let _current = context.enter().map_err(failed)?;
                let _changing = context.changing_memory();
                let mut base = 0u64;
                unsafe {
                    driver.check(
                        (driver.allocate_managed)(&mut base, whole_usize, MEM_ATTACH_GLOBAL),
                        "managed allocation",
                    )
                }
                .map_err(failed)?;
                context.driver_allocated(whole);
                let managed = Managed {
                    base,
                    bytes: whole_usize,
                    context: context.clone(),
                };
                if let Some(advise) = driver.memory_advise {
                    let ordinal = context.ordinal();
                    for advice in [MEM_ADVISE_SET_PREFERRED_LOCATION, MEM_ADVISE_SET_ACCESSED_BY] {
                        let code = unsafe { advise(base as *const c_void, whole_usize, advice, ordinal) };
                        if code != 0 && code != NOT_SUPPORTED {
                            driver.check(code, "managed memory advise").map_err(failed)?;
                        }
                    }
                }
                managed
            };
            zero(context, managed.base, managed.bytes).map_err(failed)?;
            Ok::<_, ExecutionError>(managed)
        })
        .map(Self)
    }
}

impl Managed {
    pub fn device(&self) -> u64 {
        self.base
    }
    pub fn host(&self) -> std::ptr::NonNull<u8> {
        std::ptr::NonNull::new(self.base as *mut u8).expect("managed address is non-null")
    }
    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

impl Drop for Managed {
    fn drop(&mut self) {
        let Ok(_current) = self.context.enter() else {
            tracing::warn!("HIP managed block drop: failed to enter context; skipping teardown");
            return;
        };
        let _changing = self.context.changing_memory();
        unsafe {
            if let Err(error) = self
                .context
                .driver
                .check((self.context.driver.free)(self.base as *mut c_void), "managed free")
            {
                tracing::warn!("HIP managed block drop: {error}");
            }
        }
        self.context.driver_freed(self.bytes as u64);
    }
}

pub(crate) fn can_create_host_node(context: &Context) -> Result<bool, DriverError> {
    let driver = &context.driver;
    if driver.address_reserve.is_none()
        || driver.address_free.is_none()
        || driver.physical_create.is_none()
        || driver.physical_release.is_none()
        || driver.map.is_none()
        || driver.unmap.is_none()
        || driver.set_access.is_none()
        || !virtual_memory(driver, context.ordinal())?
    {
        return Ok(false);
    }
    Ok(false)
}

pub(crate) struct HostNodeBlock(Backed<HostNode>);

impl std::ops::Deref for HostNodeBlock {
    type Target = HostNode;
    fn deref(&self) -> &HostNode {
        &self.0
    }
}

pub(crate) struct HostNode {
    base: u64,
    bytes: usize,
    handle: u64,
    context: Arc<Context>,
}

unsafe impl Send for HostNode {}
unsafe impl Sync for HostNode {}

impl HostNodeBlock {
    pub fn new(
        context: &Arc<Context>,
        entry: &Arc<dyn Entry>,
        bytes: u64,
    ) -> Result<Self, seismic_compiler::errors::ExecutionError> {
        use seismic_compiler::errors::{ExecutionError, RefusalReading};
        let failed = |error: DriverError| {
            crate::executor::allocation_error(bytes, || RefusalReading::Host)(error)
        };
        let location =
            MemoryLocation::host_for_device(&context.driver, context.ordinal()).map_err(failed)?;
        let granule = granularity(&context.driver, location).map_err(failed)?;
        let whole = bytes
            .max(1)
            .checked_next_multiple_of(granule)
            .ok_or_else(|| {
                ExecutionError::AllocationFailed("HIP host-node block size overflows".into())
            })?;
        let whole_usize = usize::try_from(whole).map_err(|_| {
            ExecutionError::AllocationFailed("HIP host-node block exceeds host address space".into())
        })?;
        let gran_usize = usize::try_from(granule).map_err(|_| {
            ExecutionError::AllocationFailed(
                "HIP host-node granularity exceeds host address space".into(),
            )
        })?;
        Backed::take(entry, whole, Wiring::Pageable, |_| {
            let driver = &context.driver;
            let reserve = memory_management_symbol(driver.address_reserve).map_err(failed)?;
            let free = memory_management_symbol(driver.address_free).map_err(failed)?;
            let create = memory_management_symbol(driver.physical_create).map_err(failed)?;
            let release = memory_management_symbol(driver.physical_release).map_err(failed)?;
            let map = memory_management_symbol(driver.map).map_err(failed)?;
            let unmap = memory_management_symbol(driver.unmap).map_err(failed)?;
            let set_access = memory_management_symbol(driver.set_access).map_err(failed)?;
            let node = {
                let _current = context.enter().map_err(failed)?;
                let _changing = context.changing_memory();
                let mut base = 0u64;
                unsafe {
                    driver.check(
                        reserve(&mut base, whole_usize, gran_usize, 0, 0),
                        "address reservation",
                    )
                }
                .map_err(failed)?;
                let properties = AllocationProperties::at(location);
                let mut handle = 0u64;
                if let Err(error) = unsafe {
                    driver.check(
                        create(&mut handle, whole_usize, &properties, 0),
                        "physical allocation",
                    )
                } {
                    unsafe {
                        free(base as *mut c_void, whole_usize);
                    }
                    return Err(failed(error));
                }
                if let Err(error) = unsafe {
                    driver.check(map(base as *mut c_void, whole_usize, 0, handle, 0), "map")
                } {
                    unsafe {
                        release(handle);
                        free(base as *mut c_void, whole_usize);
                    }
                    return Err(failed(error));
                }
                let access = [
                    AccessDescription {
                        location: MemoryLocation::device(context.ordinal()),
                        flags: 3,
                    },
                    AccessDescription { location, flags: 3 },
                ];
                if let Err(error) = unsafe {
                    driver.check(
                        set_access(base as *mut c_void, whole_usize, access.as_ptr(), access.len()),
                        "set access",
                    )
                } {
                    unsafe {
                        unmap(base as *mut c_void, whole_usize);
                        release(handle);
                        free(base as *mut c_void, whole_usize);
                    }
                    return Err(failed(error));
                }
                context.driver_allocated(whole);
                HostNode {
                    base,
                    bytes: whole_usize,
                    handle,
                    context: context.clone(),
                }
            };
            zero(context, node.base, node.bytes).map_err(failed)?;
            Ok::<_, ExecutionError>(node)
        })
        .map(Self)
    }
}

impl HostNode {
    pub fn device(&self) -> u64 {
        self.base
    }
    pub fn host(&self) -> std::ptr::NonNull<u8> {
        std::ptr::NonNull::new(self.base as *mut u8).expect("mapped host-node address is non-null")
    }
    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

impl Drop for HostNode {
    fn drop(&mut self) {
        let driver = &self.context.driver;
        let (Some(unmap), Some(release), Some(free)) =
            (driver.unmap, driver.physical_release, driver.address_free)
        else {
            return;
        };
        let Ok(_current) = self.context.enter() else {
            return;
        };
        let _changing = self.context.changing_memory();
        unsafe {
            let _ = unmap(self.base as *mut c_void, self.bytes);
            let _ = release(self.handle);
            let _ = free(self.base as *mut c_void, self.bytes);
        }
        self.context.driver_freed(self.bytes as u64);
    }
}

fn granularity(driver: &Driver, location: MemoryLocation) -> Result<u64, DriverError> {
    let granularity_of = memory_management_symbol(driver.memory_granularity)?;
    let properties = AllocationProperties::at(location);
    let mut granularity = 0usize;
    unsafe {
        // hipMemAllocationGranularityRecommended = 1
        driver.check(
            granularity_of(&mut granularity, &properties, 1),
            "allocation granularity",
        )?;
    }
    Ok(granularity as u64)
}

fn run_transfer_and_sync<E, Ev>(
    create_event: impl FnOnce() -> Result<Ev, E>,
    enqueue: impl FnOnce() -> Result<(), E>,
    record_event: impl FnOnce(&Ev) -> Result<(), E>,
    sync_event: impl FnOnce(&Ev) -> Result<(), E>,
    sync_stream: impl FnOnce(),
    destroy_event: impl FnOnce(Ev),
) -> Result<(), E> {
    let event = create_event()?;
    let result = match enqueue() {
        Err(error) => Err(error),
        Ok(()) => match record_event(&event) {
            Ok(()) => sync_event(&event),
            Err(error) => {
                sync_stream();
                Err(error)
            }
        },
    };
    destroy_event(event);
    result
}

fn transfer_and_sync(
    context: &Context,
    operation: &'static str,
    sync_operation: &'static str,
    enqueue: impl FnOnce() -> ResultCode,
) -> Result<(), DriverError> {
    let _current = context.enter()?;
    let driver = &context.driver;
    run_transfer_and_sync(
        || context.acquire_blocking_event(sync_operation),
        || driver.check(enqueue(), operation),
        |&event| {
            driver.check(
                unsafe { context.enqueue().event_record(event, context.transfer) },
                sync_operation,
            )
        },
        |&event| driver.check(unsafe { (driver.event_synchronize)(event) }, sync_operation),
        || unsafe {
            (driver.stream_synchronize)(context.transfer);
        },
        |event| context.release_blocking_event(event),
    )
}

pub(crate) const SMALL_TRANSFER_STAGING_BYTES: usize = 4096;

pub(crate) fn use_pinned_transfer_staging(bytes: usize) -> bool {
    bytes > 0 && bytes <= SMALL_TRANSFER_STAGING_BYTES
}

pub(crate) fn upload(context: &Context, pointer: u64, bytes: &[u8]) -> Result<(), DriverError> {
    if bytes.is_empty() {
        return Ok(());
    }
    if use_pinned_transfer_staging(bytes.len()) {
        let staging_guard = context
            .small_transfer_staging
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(staging) = staging_guard.as_ref() {
            debug_assert!(bytes.len() <= staging.len);
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), staging.ptr, bytes.len());
            }
            return transfer_and_sync(context, "upload", "upload synchronization", || unsafe {
                context
                    .enqueue()
                    .upload_async(pointer, staging.ptr.cast(), bytes.len(), context.transfer)
            });
        }
    }
    transfer_and_sync(context, "upload", "upload synchronization", || unsafe {
        context
            .enqueue()
            .upload_async(pointer, bytes.as_ptr().cast(), bytes.len(), context.transfer)
    })
}

pub(crate) fn zero(context: &Context, pointer: u64, bytes: usize) -> Result<(), DriverError> {
    if bytes == 0 {
        return Ok(());
    }
    transfer_and_sync(context, "zero fill", "zero fill synchronization", || unsafe {
        context
            .enqueue()
            .memset_d8_async(pointer, 0, bytes, context.transfer)
    })
}

pub(crate) fn download(
    context: &Context,
    pointer: u64,
    bytes: &mut [u8],
) -> Result<(), DriverError> {
    if bytes.is_empty() {
        return Ok(());
    }
    if use_pinned_transfer_staging(bytes.len()) {
        let staging_guard = context
            .small_transfer_staging
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(staging) = staging_guard.as_ref() {
            debug_assert!(bytes.len() <= staging.len);
            transfer_and_sync(context, "download", "download synchronization", || unsafe {
                context
                    .enqueue()
                    .download_async(staging.ptr.cast(), pointer, bytes.len(), context.transfer)
            })?;
            unsafe {
                std::ptr::copy_nonoverlapping(staging.ptr, bytes.as_mut_ptr(), bytes.len());
            }
            return Ok(());
        }
    }
    transfer_and_sync(context, "download", "download synchronization", || unsafe {
        context
            .enqueue()
            .download_async(bytes.as_mut_ptr().cast(), pointer, bytes.len(), context.transfer)
    })
}

/// `hipMemcpyKind`.
pub(crate) const HIP_MEMCPY_HOST_TO_DEVICE: c_int = 1;
pub(crate) const HIP_MEMCPY_DEVICE_TO_HOST: c_int = 2;

/// 1D memcpy node parameters for `hipGraphAddMemcpyNode1D` /
/// `hipGraphExecMemcpyNodeSetParams1D`.
#[derive(Clone, Copy)]
pub(crate) struct Memcpy1DParams {
    pub dst: *mut c_void,
    pub src: *const c_void,
    pub bytes: usize,
    pub kind: c_int,
}

impl Memcpy1DParams {
    pub(crate) fn host_to_device(dst_device: u64, src_host: *const u8, bytes: usize) -> Self {
        Self {
            dst: dst_device as *mut c_void,
            src: src_host.cast(),
            bytes,
            kind: HIP_MEMCPY_HOST_TO_DEVICE,
        }
    }

    pub(crate) fn device_to_host(dst_host: *mut u8, src_device: u64, bytes: usize) -> Self {
        Self {
            dst: dst_host.cast(),
            src: src_device as *const c_void,
            bytes,
            kind: HIP_MEMCPY_DEVICE_TO_HOST,
        }
    }
}

/// Exact ROCm `hipKernelNodeParams` layout (verified 64 bytes on x86_64):
/// ```c
/// typedef struct hipKernelNodeParams {
///   dim3 blockDim;       // offset 0  (12 bytes + 4 padding)
///   void** extra;        // offset 16
///   void* func;          // offset 24
///   dim3 gridDim;        // offset 32 (12 bytes + 4 padding)
///   void** kernelParams; // offset 48
///   unsigned int sharedMemBytes; // offset 56 (+ 4 padding)
/// } hipKernelNodeParams;
/// ```
#[repr(C)]
pub(crate) struct KernelNodeParams {
    pub block: [c_uint; 3],
    pub extra: *mut *mut c_void,
    pub function: Handle,
    pub grid: [c_uint; 3],
    pub parameters: *mut *mut c_void,
    pub shared_bytes: c_uint,
}

#[cfg(target_pointer_width = "64")]
const _: () = {
    assert!(size_of::<KernelNodeParams>() == 64);
    assert!(std::mem::offset_of!(KernelNodeParams, block) == 0);
    assert!(std::mem::offset_of!(KernelNodeParams, extra) == 16);
    assert!(std::mem::offset_of!(KernelNodeParams, function) == 24);
    assert!(std::mem::offset_of!(KernelNodeParams, grid) == 32);
    assert!(std::mem::offset_of!(KernelNodeParams, parameters) == 48);
    assert!(std::mem::offset_of!(KernelNodeParams, shared_bytes) == 56);
};

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum Edge {
    Complete,
    #[allow(dead_code)]
    Programmatic,
}

fn graph_symbol<F: Copy>(symbol: Option<F>) -> Result<F, DriverError> {
    symbol.ok_or(DriverError {
        operation: "kernel graph",
        code: 0,
        description: "the HIP runtime lacks required kernel graph entry points".into(),
    })
}

/// `hipStreamBatchMemOpParams` (verified 48 bytes).
#[repr(C)]
#[derive(Clone, Copy)]
pub(crate) struct StreamMemOp {
    operation: u32,
    address: u64,
    value: u64,
    flags: u32,
    alias: u64,
    reserved: u64,
}

const _: () = assert!(size_of::<StreamMemOp>() == 48);

/// `hipBatchMemOpNodeParams` (verified 32 bytes).
#[repr(C)]
pub(crate) struct BatchMemOpNodeParams {
    pub(crate) context: Handle,
    pub(crate) count: c_uint,
    pub(crate) operations: *mut StreamMemOp,
    pub(crate) flags: c_uint,
}

#[cfg(target_pointer_width = "64")]
const _: () = assert!(size_of::<BatchMemOpNodeParams>() == 32);

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub(crate) enum WordOperation {
    /// `hipStreamWaitValueGte` (0).
    Wait,
    /// `hipStreamWaitValueEq` (1).
    WaitEq,
    /// `hipStreamWriteValueDefault` (0).
    Write,
}

impl WordOperation {
    pub(crate) fn flags(self) -> u32 {
        match self {
            Self::Wait | Self::Write => 0,
            Self::WaitEq => 1,
        }
    }

    pub(crate) fn of(self, address: u64, value: u32) -> StreamMemOp {
        // hipStreamMemOpWaitValue32 = 1, hipStreamMemOpWriteValue32 = 2
        let operation = match self {
            Self::Wait | Self::WaitEq => 1,
            Self::Write => 2,
        };
        StreamMemOp {
            operation,
            address,
            value: u64::from(value),
            flags: self.flags(),
            alias: 0,
            reserved: 0,
        }
    }
}

struct GraphFrontier {
    frontier: Vec<Handle>,
    barrier: Option<Handle>,
    since: Option<Handle>,
    segment_root: Option<Handle>,
    gated: bool,
    seen_wait: bool,
}

impl GraphFrontier {
    fn new() -> Self {
        Self {
            frontier: Vec::new(),
            barrier: None,
            since: None,
            segment_root: None,
            gated: false,
            seen_wait: false,
        }
    }

    fn barrier_dependencies(&self) -> &[Handle] {
        &self.frontier
    }

    fn commit_barrier(&mut self, raw: Handle, is_wait: bool) {
        self.frontier.clear();
        self.frontier.push(raw);
        self.barrier = Some(raw);
        self.since = Some(raw);
        self.segment_root = None;
        self.gated |= is_wait;
        self.seen_wait |= is_wait;
    }

    fn mark_wait_barrier(&mut self) {
        self.segment_root = None;
        self.gated = true;
        self.seen_wait = true;
    }

    fn kernel_plan(&self, _edge: Edge, after: &[Handle]) -> Vec<Handle> {
        if self.seen_wait {
            return self.frontier.clone();
        }
        let mut predecessors = Vec::with_capacity(
            after.len()
                + usize::from(
                    self.since.is_some() || self.barrier.is_some() || self.segment_root.is_some(),
                ),
        );
        for &handle in after {
            if !predecessors.contains(&handle) {
                predecessors.push(handle);
            }
        }
        if predecessors.is_empty() {
            if let Some(root) = self.segment_root {
                predecessors.push(root);
            }
        }
        if let Some(since) = self.since {
            if !predecessors.contains(&since) {
                predecessors.push(since);
            }
        } else if predecessors.is_empty() {
            if let Some(barrier) = self.barrier {
                predecessors.push(barrier);
            }
        }
        predecessors
    }

    fn commit_kernel(&mut self, raw: Handle, predecessors: &[Handle]) {
        self.gated = false;
        self.since = None;
        if self.segment_root.is_none()
            && self
                .barrier
                .is_none_or(|barrier| predecessors.contains(&barrier))
        {
            self.segment_root = Some(raw);
        }
        self.frontier.retain(|handle| !predecessors.contains(handle));
        self.frontier.push(raw);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub(crate) struct DagNodeId(pub(crate) u32);

pub(crate) struct Graph {
    raw: Handle,
    uploads: Vec<Handle>,
    nodes: Vec<Handle>,
    marks: Vec<Handle>,
    operations: Vec<Handle>,
    external_ops: Vec<Handle>,
    dag_nodes: Vec<Handle>,
    dag: GraphFrontier,
    context: Arc<Context>,
}

impl Graph {
    pub fn new(context: &Arc<Context>) -> Result<Self, DriverError> {
        let create = graph_symbol(context.driver.graph_create)?;
        let _current = context.enter()?;
        let mut raw = std::ptr::null_mut();
        unsafe {
            context
                .driver
                .check(create(&mut raw, 0), "kernel graph creation")?;
        }
        Ok(Self {
            raw,
            uploads: Vec::new(),
            nodes: Vec::new(),
            marks: Vec::new(),
            operations: Vec::new(),
            external_ops: Vec::new(),
            dag_nodes: Vec::new(),
            dag: GraphFrontier::new(),
            context: context.clone(),
        })
    }

    fn next_dag_node_id(&self) -> Result<DagNodeId, DriverError> {
        let idx = u32::try_from(self.dag_nodes.len()).map_err(|_| DriverError {
            operation: "kernel graph dag node",
            code: 0,
            description: "HIP graph DAG node count exceeds u32".into(),
        })?;
        Ok(DagNodeId(idx))
    }

    fn push_dag_node(&mut self, raw: Handle) -> Result<DagNodeId, DriverError> {
        let id = self.next_dag_node_id()?;
        self.dag_nodes.push(raw);
        Ok(id)
    }

    fn resolve_dag_deps(&self, deps: &[DagNodeId]) -> Result<Vec<Handle>, DriverError> {
        let mut handles = Vec::with_capacity(deps.len());
        for &DagNodeId(idx) in deps {
            let &raw = self.dag_nodes.get(idx as usize).ok_or(DriverError {
                operation: "kernel graph dag dependency",
                code: 0,
                description: "DAG dependency node id out of range".into(),
            })?;
            if !handles.contains(&raw) {
                handles.push(raw);
            }
        }
        Ok(handles)
    }

    fn add_memcpy_node_raw(
        &mut self,
        params: &Memcpy1DParams,
        dependencies: &[Handle],
    ) -> Result<(Handle, DagNodeId), DriverError> {
        let add = graph_symbol(self.context.driver.graph_add_memcpy_node_1d)?;
        if params.bytes == 0 {
            return Err(DriverError {
                operation: "kernel graph memcpy node",
                code: 0,
                description: "memcpy graph node byte count must be > 0".into(),
            });
        }
        let id = self.next_dag_node_id()?;
        let _current = self.context.enter()?;
        let mut raw = std::ptr::null_mut();
        unsafe {
            self.context.driver.check(
                add(
                    &mut raw,
                    self.raw,
                    dependencies.as_ptr(),
                    dependencies.len(),
                    params.dst,
                    params.src,
                    params.bytes,
                    params.kind,
                ),
                "kernel graph memcpy node",
            )?;
        }
        self.dag_nodes.push(raw);
        Ok((raw, id))
    }

    fn add_batch_mem_op_node_raw(
        &mut self,
        ops: &[StreamMemOp],
        dependencies: &[Handle],
    ) -> Result<(Handle, DagNodeId), DriverError> {
        let add = graph_symbol(self.context.driver.graph_add_batch_mem_op_node)?;
        if ops.is_empty() {
            return Err(DriverError {
                operation: "kernel graph batch mem op node",
                code: 0,
                description: "batch mem op node must contain >= 1 op".into(),
            });
        }
        let count = c_uint::try_from(ops.len()).map_err(|_| DriverError {
            operation: "kernel graph batch mem op node",
            code: 0,
            description: "batch mem op count exceeds u32".into(),
        })?;
        let id = self.next_dag_node_id()?;
        let _current = self.context.enter()?;
        let mut raw = std::ptr::null_mut();
        let mut owned: Vec<StreamMemOp> = ops.to_vec();
        let params = BatchMemOpNodeParams {
            context: self.context.raw,
            count,
            operations: owned.as_mut_ptr(),
            flags: 0,
        };
        unsafe {
            self.context.driver.check(
                add(
                    &mut raw,
                    self.raw,
                    dependencies.as_ptr(),
                    dependencies.len(),
                    &params,
                ),
                "kernel graph batch mem op node",
            )?;
        }
        self.dag_nodes.push(raw);
        Ok((raw, id))
    }

    fn add_kernel_node_raw(
        &mut self,
        node: &KernelNodeParams,
        dependencies: &[Handle],
    ) -> Result<(Handle, DagNodeId), DriverError> {
        let add = graph_symbol(self.context.driver.graph_add_kernel_node)?;
        let id = self.next_dag_node_id()?;
        let _current = self.context.enter()?;
        let mut raw = std::ptr::null_mut();
        unsafe {
            self.context.driver.check(
                add(
                    &mut raw,
                    self.raw,
                    dependencies.as_ptr(),
                    dependencies.len(),
                    node,
                ),
                "kernel graph node",
            )?;
        }
        self.dag_nodes.push(raw);
        Ok((raw, id))
    }

    pub fn push_upload_deps(
        &mut self,
        dst_device: u64,
        src_host: *const u8,
        bytes: usize,
        deps: &[DagNodeId],
    ) -> Result<DagNodeId, DriverError> {
        let dependencies = self.resolve_dag_deps(deps)?;
        let params = Memcpy1DParams::host_to_device(dst_device, src_host, bytes);
        let (raw, id) = self.add_memcpy_node_raw(&params, &dependencies)?;
        self.uploads.push(raw);
        Ok(id)
    }

    pub fn push_memcpy_dtoh_deps(
        &mut self,
        dst_host: *mut u8,
        src_device: u64,
        bytes: usize,
        deps: &[DagNodeId],
    ) -> Result<DagNodeId, DriverError> {
        let dependencies = self.resolve_dag_deps(deps)?;
        let params = Memcpy1DParams::device_to_host(dst_host, src_device, bytes);
        let (_raw, id) = self.add_memcpy_node_raw(&params, &dependencies)?;
        Ok(id)
    }

    pub fn push_memcpy_htod_deps(
        &mut self,
        dst_device: u64,
        src_host: *const u8,
        bytes: usize,
        deps: &[DagNodeId],
    ) -> Result<DagNodeId, DriverError> {
        let dependencies = self.resolve_dag_deps(deps)?;
        let params = Memcpy1DParams::host_to_device(dst_device, src_host, bytes);
        let (_raw, id) = self.add_memcpy_node_raw(&params, &dependencies)?;
        Ok(id)
    }

    pub fn push_batch_mem_ops_deps(
        &mut self,
        ops: &[StreamMemOp],
        deps: &[DagNodeId],
    ) -> Result<DagNodeId, DriverError> {
        let dependencies = self.resolve_dag_deps(deps)?;
        let (_raw, id) = self.add_batch_mem_op_node_raw(ops, &dependencies)?;
        Ok(id)
    }

    pub fn push_raw_kernel_deps(
        &mut self,
        node: &KernelNodeParams,
        deps: &[DagNodeId],
    ) -> Result<DagNodeId, DriverError> {
        let dependencies = self.resolve_dag_deps(deps)?;
        let (_raw, id) = self.add_kernel_node_raw(node, &dependencies)?;
        Ok(id)
    }

    pub fn push_kernel_deps(
        &mut self,
        node: &KernelNodeParams,
        _edge: Edge,
        after: &[usize],
        external_deps: &[DagNodeId],
        _allow_programmatic: bool,
    ) -> Result<DagNodeId, DriverError> {
        let ext_handles = self.resolve_dag_deps(external_deps)?;
        let mut predecessors = Vec::with_capacity(after.len() + ext_handles.len());
        for &node_idx in after {
            let handle = self.nodes[node_idx];
            if !predecessors.contains(&handle) {
                predecessors.push(handle);
            }
        }
        for handle in ext_handles {
            if !predecessors.contains(&handle) {
                predecessors.push(handle);
            }
        }
        let (raw, id) = self.add_kernel_node_raw(node, &predecessors)?;
        self.nodes.push(raw);
        Ok(id)
    }

    #[allow(dead_code)]
    pub fn add_dag_dependencies(
        &mut self,
        from: &[DagNodeId],
        to: DagNodeId,
    ) -> Result<(), DriverError> {
        if from.is_empty() {
            return Ok(());
        }
        let connect = graph_symbol(self.context.driver.graph_add_dependencies)?;
        let from_handles = self.resolve_dag_deps(from)?;
        let to_handle = *self.dag_nodes.get(to.0 as usize).ok_or(DriverError {
            operation: "kernel graph dag dependency",
            code: 0,
            description: "DAG target node id out of range".into(),
        })?;
        let to_handles = vec![to_handle; from_handles.len()];
        let _current = self.context.enter()?;
        unsafe {
            self.context.driver.check(
                connect(
                    self.raw,
                    from_handles.as_ptr(),
                    to_handles.as_ptr(),
                    from_handles.len(),
                ),
                "kernel graph edge",
            )
        }
    }

    pub fn push_upload(
        &mut self,
        dst_device: u64,
        src_host: *const u8,
        bytes: usize,
    ) -> Result<(), DriverError> {
        let dependencies = self.dag.barrier_dependencies().to_vec();
        let params = Memcpy1DParams::host_to_device(dst_device, src_host, bytes);
        let (raw, _id) = self.add_memcpy_node_raw(&params, &dependencies)?;
        self.uploads.push(raw);
        self.dag.commit_barrier(raw, false);
        Ok(())
    }

    pub fn push_mark(&mut self, event: &Event) -> Result<(), DriverError> {
        let raw = self.push_event(event)?;
        self.marks.push(raw);
        Ok(())
    }

    pub fn push_event(&mut self, event: &Event) -> Result<Handle, DriverError> {
        let add = graph_symbol(self.context.driver.graph_add_event_record_node)?;
        let _ = self.next_dag_node_id()?;
        let mut raw = std::ptr::null_mut();
        {
            let _current = self.context.enter()?;
            let dependencies = self.dag.barrier_dependencies();
            unsafe {
                self.context.driver.check(
                    add(
                        &mut raw,
                        self.raw,
                        dependencies.as_ptr(),
                        dependencies.len(),
                        event.raw(),
                    ),
                    "kernel graph event record node",
                )?;
            }
        }
        let _ = self.push_dag_node(raw)?;
        self.dag.commit_barrier(raw, false);
        Ok(raw)
    }

    pub fn push_word(
        &mut self,
        operation: WordOperation,
        address: u64,
        value: u32,
    ) -> Result<(), DriverError> {
        let dependencies = self.dag.barrier_dependencies().to_vec();
        let word = operation.of(address, value);
        let (raw, _id) = self.add_batch_mem_op_node_raw(&[word], &dependencies)?;
        self.operations.push(raw);
        self.dag.commit_barrier(
            raw,
            matches!(operation, WordOperation::Wait | WordOperation::WaitEq),
        );
        Ok(())
    }

    pub fn mark_wait_barrier(&mut self) {
        self.dag.mark_wait_barrier();
    }

    pub fn push_kernel(
        &mut self,
        node: &KernelNodeParams,
        edge: Edge,
        after: &[usize],
    ) -> Result<(), DriverError> {
        let after = after.iter().map(|&idx| self.nodes[idx]).collect::<Vec<_>>();
        let predecessors = self.dag.kernel_plan(edge, &after);
        let (raw, _id) = self.add_kernel_node_raw(node, &predecessors)?;
        self.nodes.push(raw);
        self.dag.commit_kernel(raw, &predecessors);
        Ok(())
    }

    pub fn push_batch_mem_ops(
        &mut self,
        ops: &[StreamMemOp],
        has_wait: bool,
    ) -> Result<Handle, DriverError> {
        let dependencies = self.dag.barrier_dependencies().to_vec();
        let (raw, _id) = self.add_batch_mem_op_node_raw(ops, &dependencies)?;
        self.external_ops.push(raw);
        self.dag.commit_barrier(raw, has_wait);
        Ok(raw)
    }

    pub fn push_raw_kernel(
        &mut self,
        node: &KernelNodeParams,
        host_gated: bool,
    ) -> Result<Handle, DriverError> {
        let dependencies = self.dag.barrier_dependencies().to_vec();
        let (raw, _id) = self.add_kernel_node_raw(node, &dependencies)?;
        self.external_ops.push(raw);
        self.dag.commit_barrier(raw, host_gated);
        Ok(raw)
    }

    pub fn push_external_memcpy(&mut self, params: &Memcpy1DParams) -> Result<Handle, DriverError> {
        let dependencies = self.dag.barrier_dependencies().to_vec();
        let (raw, _id) = self.add_memcpy_node_raw(params, &dependencies)?;
        self.external_ops.push(raw);
        self.dag.commit_barrier(raw, false);
        Ok(raw)
    }

    pub fn upload_node_at(&self, index: usize) -> Option<Handle> {
        self.uploads.get(index).copied()
    }

    pub fn node(&self, index: usize) -> Handle {
        self.nodes[index]
    }

    pub fn mark(&self, index: usize) -> Handle {
        self.marks[index]
    }

    pub fn word(&self, index: usize) -> Handle {
        self.operations[index]
    }

    pub fn external_op(&self, index: usize) -> Handle {
        self.external_ops[index]
    }

    pub fn instantiate(&self) -> Result<GraphExec, DriverError> {
        let instantiate = graph_symbol(self.context.driver.graph_instantiate)?;
        let _current = self.context.enter()?;
        let mut raw = std::ptr::null_mut();
        unsafe {
            let _changing = self.context.changing_memory();
            self.context.driver.check(
                instantiate(&mut raw, self.raw, 0),
                "kernel graph instantiation",
            )?;
        }
        Ok(GraphExec {
            raw,
            context: self.context.clone(),
        })
    }
}

unsafe impl Send for Graph {}
unsafe impl Sync for Graph {}

impl Drop for Graph {
    fn drop(&mut self) {
        if let (Some(destroy), Ok(_current)) =
            (self.context.driver.graph_destroy, self.context.enter())
        {
            unsafe {
                destroy(self.raw);
            }
        }
    }
}

pub(crate) struct GraphExec {
    raw: Handle,
    context: Arc<Context>,
}

unsafe impl Send for GraphExec {}
unsafe impl Sync for GraphExec {}

impl GraphExec {
    pub fn upload(&self, stream: &Stream) -> Result<(), DriverError> {
        let upload = graph_symbol(self.context.driver.graph_upload)?;
        let _current = self.context.enter()?;
        unsafe {
            self.context
                .driver
                .check(upload(self.raw, stream.raw()), "kernel graph upload")
        }
    }

    pub fn set_kernel(&self, node: Handle, params: &KernelNodeParams) -> Result<(), DriverError> {
        let set = graph_symbol(self.context.driver.graph_exec_kernel_node_set_params)?;
        let _current = self.context.enter()?;
        unsafe {
            self.context
                .driver
                .check(set(self.raw, node, params), "kernel graph node parameter update")
        }
    }

    pub fn set_upload(
        &self,
        node: Handle,
        dst_device: u64,
        src_host: *const u8,
        bytes: usize,
    ) -> Result<(), DriverError> {
        let params = Memcpy1DParams::host_to_device(dst_device, src_host, bytes);
        self.set_memcpy(node, &params)
    }

    pub fn set_memcpy(&self, node: Handle, params: &Memcpy1DParams) -> Result<(), DriverError> {
        let set = graph_symbol(self.context.driver.graph_exec_memcpy_node_set_params_1d)?;
        let _current = self.context.enter()?;
        unsafe {
            self.context.driver.check(
                set(self.raw, node, params.dst, params.src, params.bytes, params.kind),
                "kernel graph memcpy node parameter update",
            )
        }
    }

    pub fn set_event(&self, node: Handle, event: &Event) -> Result<(), DriverError> {
        let set = graph_symbol(self.context.driver.graph_exec_event_record_node_set_event)?;
        let _current = self.context.enter()?;
        unsafe {
            self.context
                .driver
                .check(set(self.raw, node, event.raw()), "kernel graph event update")
        }
    }

    pub fn set_word(
        &self,
        node: Handle,
        operation: WordOperation,
        address: u64,
        value: u32,
    ) -> Result<(), DriverError> {
        let set = graph_symbol(self.context.driver.graph_exec_batch_mem_op_node_set_params)?;
        let _current = self.context.enter()?;
        let mut word = operation.of(address, value);
        let params = BatchMemOpNodeParams {
            context: self.context.raw,
            count: 1,
            operations: &mut word,
            flags: 0,
        };
        unsafe {
            self.context
                .driver
                .check(set(self.raw, node, &params), "kernel graph word operation update")
        }
    }

    pub fn set_batch_mem_ops(&self, node: Handle, ops: &[StreamMemOp]) -> Result<(), DriverError> {
        let set = graph_symbol(self.context.driver.graph_exec_batch_mem_op_node_set_params)?;
        let count = c_uint::try_from(ops.len()).map_err(|_| DriverError {
            operation: "kernel graph batch mem op update",
            code: 0,
            description: "batch mem op count exceeds u32".into(),
        })?;
        let _current = self.context.enter()?;
        let mut owned: Vec<StreamMemOp> = ops.to_vec();
        let params = BatchMemOpNodeParams {
            context: self.context.raw,
            count,
            operations: owned.as_mut_ptr(),
            flags: 0,
        };
        unsafe {
            self.context
                .driver
                .check(set(self.raw, node, &params), "kernel graph batch mem op update")
        }
    }

    pub fn set_enabled(&self, node: Handle, enabled: bool) -> Result<(), DriverError> {
        let set = graph_symbol(self.context.driver.graph_node_set_enabled)?;
        let _current = self.context.enter()?;
        unsafe {
            self.context.driver.check(
                set(self.raw, node, c_uint::from(enabled)),
                "kernel graph node enable",
            )
        }
    }

    pub fn launch(&self, stream: &Stream) -> Result<(), DriverError> {
        let _current = self.context.enter()?;
        let Some(status) = (unsafe { self.context.enqueue().graph_launch(self.raw, stream.raw()) })
        else {
            return graph_symbol::<()>(None);
        };
        self.context.driver.check(status, "kernel graph launch")
    }
}

impl Drop for GraphExec {
    fn drop(&mut self) {
        if let (Some(destroy), Ok(_current)) =
            (self.context.driver.graph_exec_destroy, self.context.enter())
        {
            let _changing = self.context.changing_memory();
            unsafe {
                destroy(self.raw);
            }
        }
    }
}

/// Pinned host memory mapped into the device address space with fine-grain
/// coherence (`hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent`).
pub(crate) struct HostMapped(Backed<Mapped>);

impl std::ops::Deref for HostMapped {
    type Target = Mapped;
    fn deref(&self) -> &Mapped {
        &self.0
    }
}

impl HostMapped {
    pub fn new(
        context: &Arc<Context>,
        entry: &Arc<dyn Entry>,
        bytes: usize,
    ) -> Result<Self, seismic_compiler::errors::ExecutionError> {
        Backed::take(entry, host_pages_of(bytes)?, Wiring::Wired, |_| {
            Mapped::allocate(context, bytes)
        })
        .map(Self)
    }
}

pub(crate) struct Mapped {
    host: *mut u8,
    pub device: u64,
    pub bytes: usize,
    context: Arc<Context>,
}

unsafe impl Send for Mapped {}
unsafe impl Sync for Mapped {}

impl Mapped {
    fn allocate(
        context: &Arc<Context>,
        bytes: usize,
    ) -> Result<Self, seismic_compiler::errors::ExecutionError> {
        // hipHostMallocPortable (0x1) | hipHostMallocMapped (0x2) | hipHostMallocCoherent (0x4000_0000)
        // Fine-grain coherence ensures host writes are immediately visible to parked GPU kernels.
        const MAPPED_COHERENT: c_uint = 0x1 | 0x2 | 0x4000_0000;
        let failed = || {
            crate::executor::allocation_error(bytes as u64, || {
                seismic_compiler::errors::RefusalReading::Host
            })
        };
        let _current = context.enter().map_err(failed())?;
        let mut host = std::ptr::null_mut();
        let changing = context.changing_memory();
        unsafe {
            context
                .driver
                .check(
                    (context.driver.host_alloc)(&mut host, bytes.max(1), MAPPED_COHERENT),
                    "mapped host allocation",
                )
                .map_err(failed())?;
            let mut mapped = Self {
                host: host.cast(),
                device: 0,
                bytes,
                context: context.clone(),
            };
            drop(changing);
            context
                .driver
                .check(
                    (context.driver.host_device_pointer)(&mut mapped.device, host, 0),
                    "mapped host device pointer",
                )
                .map_err(failed())?;
            Ok(mapped)
        }
    }

    pub fn write_at(&self, offset: usize, bytes: &[u8]) {
        assert!(
            offset
                .checked_add(bytes.len())
                .is_some_and(|end| end <= self.bytes),
            "Mapped::write_at precondition: [{offset}, {offset}+{}) exceeds {} bytes",
            bytes.len(),
            self.bytes
        );
        unsafe {
            std::ptr::copy_nonoverlapping(bytes.as_ptr(), self.host.add(offset), bytes.len());
        }
    }

    pub fn host(&self) -> *mut u8 {
        self.host
    }

    pub fn read_at(&self, offset: usize, bytes: &mut [u8]) {
        assert!(
            offset
                .checked_add(bytes.len())
                .is_some_and(|end| end <= self.bytes),
            "Mapped::read_at precondition: [{offset}, {offset}+{}) exceeds {} bytes",
            bytes.len(),
            self.bytes
        );
        unsafe {
            std::ptr::copy_nonoverlapping(self.host.add(offset), bytes.as_mut_ptr(), bytes.len());
        }
    }
}

impl Drop for Mapped {
    fn drop(&mut self) {
        if let Ok(_current) = self.context.enter() {
            let _changing = self.context.changing_memory();
            unsafe {
                (self.context.driver.free_host)(self.host.cast());
            }
        }
    }
}

fn host_pages_of(bytes: usize) -> Result<u64, seismic_compiler::errors::ExecutionError> {
    let page = seismic_memory::host_page().map_err(|error| {
        seismic_compiler::errors::ExecutionError::AllocationFailed(format!("the host page: {error}"))
    })?;
    (bytes.max(1) as u64)
        .checked_next_multiple_of(page)
        .ok_or_else(|| {
            seismic_compiler::errors::ExecutionError::AllocationFailed(
                "a pinned host allocation overflows".into(),
            )
        })
}

pub(crate) struct PinnedUpload(Backed<Pinned>);

impl std::ops::Deref for PinnedUpload {
    type Target = Pinned;
    fn deref(&self) -> &Pinned {
        &self.0
    }
}

impl std::ops::DerefMut for PinnedUpload {
    fn deref_mut(&mut self) -> &mut Pinned {
        &mut self.0
    }
}

impl PinnedUpload {
    pub fn new(
        context: &Arc<Context>,
        entry: &Arc<dyn Entry>,
        bytes: usize,
    ) -> Result<Self, seismic_compiler::errors::ExecutionError> {
        Backed::take(entry, host_pages_of(bytes)?, Wiring::Wired, |_| {
            Pinned::allocate(context, bytes)
        })
        .map(Self)
    }
}

pub(crate) struct Pinned {
    pointer: *mut u8,
    bytes: usize,
    context: Arc<Context>,
}

unsafe impl Send for Pinned {}

impl Pinned {
    fn allocate(
        context: &Arc<Context>,
        bytes: usize,
    ) -> Result<Self, seismic_compiler::errors::ExecutionError> {
        let failed = || {
            crate::executor::allocation_error(bytes as u64, || {
                seismic_compiler::errors::RefusalReading::Host
            })
        };
        let _current = context.enter().map_err(failed())?;
        let mut pointer = std::ptr::null_mut();
        unsafe {
            let _changing = context.changing_memory();
            context
                .driver
                .check(
                    (context.driver.allocate_host)(&mut pointer, bytes.max(1)),
                    "pinned host allocation",
                )
                .map_err(failed())?;
        }
        Ok(Self {
            pointer: pointer.cast(),
            bytes,
            context: context.clone(),
        })
    }

    pub fn bytes_mut(&mut self) -> &mut [u8] {
        unsafe { std::slice::from_raw_parts_mut(self.pointer, self.bytes) }
    }

    pub fn upload(
        &self,
        stream: &Stream,
        source_offset: usize,
        destination: u64,
        bytes: usize,
    ) -> Result<(), DriverError> {
        assert!(
            source_offset
                .checked_add(bytes)
                .is_some_and(|end| end <= self.bytes),
            "PinnedUpload::upload source range exceeds its private staging allocation"
        );
        if bytes == 0 {
            return Ok(());
        }
        assert!(
            Arc::ptr_eq(&self.context, stream.context()),
            "PinnedUpload::upload precondition: staging and stream belong to one opened HIP context"
        );
        let _current = self.context.enter()?;
        let status = unsafe {
            self.context.enqueue().upload_async(
                destination,
                self.pointer.add(source_offset).cast(),
                bytes,
                stream.raw(),
            )
        };
        self.context.driver.check(status, "asynchronous upload")
    }
}

impl Drop for Pinned {
    fn drop(&mut self) {
        if let Ok(_current) = self.context.enter() {
            let _changing = self.context.changing_memory();
            unsafe {
                (self.context.driver.free_host)(self.pointer.cast());
            }
        }
    }
}

pub(crate) struct ModuleInner {
    pub raw: Handle,
    pub context: Arc<Context>,
    taken: u64,
    _charge: Option<Charge>,
}

impl DropInChange for ModuleInner {
    fn drop_entry(&self) -> Option<&Arc<dyn Entry>> {
        self._charge.as_ref().map(Charge::entry)
    }

    fn before_drop(&mut self) {
        if let Ok(_current) = self.context.enter() {
            unsafe {
                let _changing = self.context.changing_memory();
                (self.context.driver.module_unload)(self.raw);
            }
            self.context.driver_freed(self.taken);
        }
    }
}

pub(crate) struct Module(ScopedDrop<ModuleInner>);

impl std::ops::Deref for Module {
    type Target = ModuleInner;
    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

unsafe impl Send for Module {}
unsafe impl Sync for Module {}

#[derive(Clone, Debug)]
pub(crate) enum JitError {
    #[allow(dead_code)]
    Toolchain { error: DriverError, log: String },
    Driver(DriverError),
    #[allow(dead_code)]
    MalformedImage(String),
}

/// Load an HSACO code object and every named entry function of it.
pub(crate) fn load_module(
    context: &Arc<Context>,
    image: &[u8],
    entries: &[&str],
) -> Result<(Module, Vec<Handle>), JitError> {
    let driver = &context.driver;
    let names: Vec<std::ffi::CString> = entries
        .iter()
        .map(|entry| {
            std::ffi::CString::new(*entry)
                .expect("HIP entry name precondition: entry names contain no NUL byte")
        })
        .collect();
    let change = context.own_entry.get().map(|entry| (entry, entry.change()));
    let loaded = context.taken_by(|| {
        let mut raw = std::ptr::null_mut();
        let status = unsafe { (driver.module_load_data)(&mut raw, image.as_ptr().cast()) };
        if let Err(error) = driver.check(status, "HSACO image loading") {
            return Ok(Err(JitError::Driver(error)));
        }
        let mut functions = Vec::with_capacity(names.len());
        for name in &names {
            let mut function: Handle = std::ptr::null_mut();
            let lookup = unsafe {
                driver.check(
                    (driver.module_function)(&mut function, raw, name.as_ptr()),
                    "kernel lookup",
                )
            };
            if let Err(error) = lookup {
                unsafe {
                    (driver.module_unload)(raw);
                }
                return Ok(Err(JitError::Driver(error)));
            }
            functions.push(function);
        }
        Ok(Ok((raw, functions)))
    });
    let (loaded, taken) = loaded.map_err(JitError::Driver)?;
    let (raw, functions) = loaded?;
    context.driver_allocated(taken);
    let module = Module(ScopedDrop::new(ModuleInner {
        raw,
        context: context.clone(),
        taken,
        _charge: change
            .as_ref()
            .map(|(entry, change)| Charge::took(change, entry, taken, Wiring::Pageable)),
    }));
    drop(change);
    for (&name, &function) in entries.iter().zip(&functions) {
        context
            .reserve_function_stack(name, function)
            .map_err(JitError::Driver)?;
    }
    Ok((module, functions))
}

#[allow(dead_code)]
pub(crate) fn module_defines(module: &Module, name: &str) -> Result<bool, DriverError> {
    // hipErrorNotFound = 500
    const NOT_FOUND: ResultCode = 500;
    let _current = module.context.enter()?;
    let name = std::ffi::CString::new(name)
        .expect("module global precondition: names contain no NUL byte");
    let mut pointer = 0u64;
    let mut bytes = 0usize;
    let status = unsafe {
        (module.context.driver.module_global)(&mut pointer, &mut bytes, module.raw, name.as_ptr())
    };
    if status == NOT_FOUND {
        return Ok(false);
    }
    module.context.driver.check(status, "module global lookup")?;
    Ok(true)
}

pub(crate) fn function_attribute(
    context: &Arc<Context>,
    function: Handle,
    key: c_int,
) -> Result<i32, DriverError> {
    let _current = context.enter()?;
    let mut value = 0;
    unsafe {
        context.driver.check(
            (context.driver.function_attribute)(&mut value, key, function),
            "native function attribute",
        )?;
    }
    Ok(value)
}

pub(crate) fn set_function_attribute(
    context: &Arc<Context>,
    function: Handle,
    key: c_int,
    value: c_int,
) -> Result<(), DriverError> {
    let _current = context.enter()?;
    unsafe {
        context.driver.check(
            (context.driver.function_set_attribute)(function.cast(), key, value),
            "native function attribute update",
        )
    }
}

pub(crate) fn occupancy_max_active_blocks(
    context: &Arc<Context>,
    function: Handle,
    block_threads: u32,
    dynamic_shared_bytes: u64,
) -> Result<u32, DriverError> {
    let _current = context.enter()?;
    let block_threads = c_int::try_from(block_threads).map_err(|_| DriverError {
        operation: "native function occupancy query",
        code: -1,
        description: "block thread count exceeds driver ABI".into(),
    })?;
    let dynamic_shared_bytes = usize::try_from(dynamic_shared_bytes).map_err(|_| DriverError {
        operation: "native function occupancy query",
        code: -1,
        description: "dynamic shared byte count exceeds driver ABI".into(),
    })?;
    let mut blocks = 0;
    unsafe {
        context.driver.check(
            (context.driver.occupancy_max_active_blocks)(
                &mut blocks,
                function,
                block_threads,
                dynamic_shared_bytes,
            ),
            "native function occupancy query",
        )?;
    }
    u32::try_from(blocks).map_err(|_| DriverError {
        operation: "native function occupancy query",
        code: -1,
        description: "driver returned a negative active-block count".into(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn device_granularity_follows_virtual_memory_support() {
        let refused = || -> Result<u64, DriverError> {
            Err(DriverError {
                operation: "allocation granularity",
                code: 801,
                description: "operation not supported".into(),
            })
        };
        assert_eq!(
            device_memory_granularity(false, || panic!("not queried")).unwrap(),
            LINEAR_PAGE
        );
        assert_eq!(
            device_memory_granularity(true, || Ok(4 << 20)).unwrap(),
            4 << 20
        );
        assert_eq!(device_memory_granularity(true, refused).unwrap_err().code, 801);
    }

    #[test]
    fn live_hip_driver_and_kernel_execution() {
        let Ok(driver) = Driver::load() else {
            return;
        };
        let mut count = 0;
        unsafe {
            driver
                .check((driver.device_count)(&mut count), "device count")
                .unwrap();
        }
        if count == 0 {
            return;
        }
        let gcn_arch = driver.gcn_arch_name(0).unwrap();
        assert!(gcn_arch.starts_with("gfx"), "unexpected gcnArchName: {gcn_arch}");
        let ctx = Context::retain(driver, 0).unwrap();
        let src = r#"
extern "C" __global__ void add_const(unsigned int* out, unsigned int val) {
    out[threadIdx.x] = val + 7u;
}
"#;
        let hsaco = crate::hiprtc::compile_named(src, "add_const.hip", &gcn_arch, &["add_const"])
            .expect("hiprtc compiles add_const");
        let (_module, funcs) = load_module(&ctx, &hsaco.image, &["add_const"]).unwrap();
        let alloc = Allocation::new(&ctx, 16).unwrap();
        let stream = Stream::new(&ctx).unwrap();
        let mut ptr = alloc.pointer;
        let mut val: u32 = 35;
        let mut params = [
            (&mut ptr as *mut u64).cast::<c_void>(),
            (&mut val as *mut u32).cast::<c_void>(),
        ];
        {
            let _cur = ctx.enter().unwrap();
            let status = unsafe {
                ctx.enqueue().launch(
                    false,
                    funcs[0],
                    [1, 1, 1],
                    [1, 1, 1],
                    0,
                    stream.raw(),
                    params.as_mut_ptr(),
                    std::ptr::null_mut(),
                )
            };
            ctx.driver.check(status, "launch").unwrap();
        }
        stream.synchronize().unwrap();
        let mut out = [0u8; 4];
        alloc.download_at(0, &mut out).unwrap();
        assert_eq!(u32::from_le_bytes(out), 42);
    }
}
