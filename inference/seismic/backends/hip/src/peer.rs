//! Public HIP peer-to-peer, portable mapped memory, batched stream memory
//! operations, and explicit graph primitives for cross-device collectives.

pub use crate::driver::DriverError;
use crate::driver::{
    BatchMemOpNodeParams, Context, Driver, Handle, KernelNodeParams, Memcpy1DParams, StreamMemOp,
    WordOperation,
};
use std::ffi::{c_int, c_uint, c_void, CString};
use std::sync::{Arc, Mutex};

/// `hipStreamNonBlocking`.
const HIP_STREAM_NON_BLOCKING: c_uint = 1;
/// `hipEventBlockingSync`.
const HIP_EVENT_BLOCKING_SYNC: c_uint = 1;
/// `hipEventDisableTiming`.
const HIP_EVENT_DISABLE_TIMING: c_uint = 2;
/// `hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent`.
const HIP_HOST_MALLOC_PORTABLE_MAPPED_COHERENT: c_uint = 1 | 2 | 0x4000_0000;
/// `hipHostMallocPortable | hipHostMallocMapped | hipHostMallocWriteCombined`.
const HIP_HOST_MALLOC_PORTABLE_MAPPED_WC: c_uint = 1 | 2 | 4;
/// `hipErrorPeerAccessAlreadyEnabled`.
const HIP_ERROR_PEER_ACCESS_ALREADY_ENABLED: c_int = 704;
/// `hipDeviceAttributeHostNumaId`.
const HIP_DEVICE_ATTRIBUTE_HOST_NUMA_ID: c_int = 92;
/// `hipHostRegisterMapped`.
const HIP_HOST_REGISTER_MAPPED: c_uint = 2;
/// `hipHostRegisterPortable | hipHostRegisterMapped`.
const HIP_HOST_REGISTER_PORTABLE_MAPPED: c_uint = 1 | 2;

enum PortableMappedBacking {
    HipHostAlloc,
    SharedRegistered(seismic_memory::SharedHostMapping),
    Quarantined,
}

struct PeerMappedView {
    raw_ctx: usize,
    dev_ptr: u64,
    view: Option<seismic_memory::SharedHostView>,
    context: Arc<Context>,
}

impl Drop for PeerMappedView {
    fn drop(&mut self) {
        let Some(view) = self.view.take() else {
            return;
        };
        let host = view.as_ptr();
        let driver = &self.context.driver;
        let context = &self.context;
        let mut view = Some(view);
        let unmapped = teardown_mmap_registered(
            || {
                let Ok(_current) = context.enter() else {
                    return false;
                };
                let _changing = context.changing_memory();
                unsafe {
                    driver
                        .check((driver.host_unregister)(host.cast()), "peer host unregister")
                        .is_ok()
                }
            },
            || {
                drop(view.take());
            },
        );
        if !unmapped {
            if let Some(retained) = view.take() {
                retained.quarantine();
            }
        }
    }
}

fn is_non_terminal_host_register_error(code: i32) -> bool {
    matches!(code, 1 | 304 | 801)
}

fn teardown_mmap_registered<U, M>(unregister: U, unmap: M) -> bool
where
    U: FnOnce() -> bool,
    M: FnOnce(),
{
    if unregister() {
        unmap();
        true
    } else {
        false
    }
}

/// A single 32-bit stream/graph memory operation in a batch.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BatchOpKind {
    WaitGeq,
    WaitEq,
    Write,
}

impl BatchOpKind {
    pub(crate) fn to_raw(self, address: u64, value: u32) -> StreamMemOp {
        match self {
            Self::WaitGeq => WordOperation::Wait.of(address, value),
            Self::WaitEq => WordOperation::WaitEq.of(address, value),
            Self::Write => WordOperation::Write.of(address, value),
        }
    }

    pub(crate) fn is_wait(self) -> bool {
        matches!(self, Self::WaitGeq | Self::WaitEq)
    }

    pub(crate) fn tag(self) -> u64 {
        match self {
            Self::WaitGeq => 1,
            Self::WaitEq => 2,
            Self::Write => 3,
        }
    }
}

pub struct PeerContextGuard<'a>(#[allow(dead_code)] crate::driver::Current<'a>);

#[derive(Clone)]
pub struct PeerContext {
    context: Arc<Context>,
}

impl PeerContext {
    pub fn retain(ordinal: u32) -> Result<Self, DriverError> {
        let driver = Driver::load().map_err(|description| DriverError {
            operation: "driver load",
            code: 0,
            description,
        })?;
        let ordinal = c_int::try_from(ordinal).map_err(|_| DriverError {
            operation: "primary context retain",
            code: 0,
            description: "HIP device ordinal exceeds driver ABI".into(),
        })?;
        let context = Context::retain(driver, ordinal)?;
        Ok(Self { context })
    }

    pub fn ordinal(&self) -> u32 {
        self.context.ordinal() as u32
    }

    pub fn enter(&self) -> Result<PeerContextGuard<'_>, DriverError> {
        self.context.enter().map(PeerContextGuard)
    }

    pub fn driver_version(&self) -> Result<i32, DriverError> {
        self.context.driver.version()
    }

    pub fn can_access_peer(&self, peer: &Self) -> Result<bool, DriverError> {
        self.context
            .driver
            .can_access_peer(self.context.ordinal(), peer.context.ordinal())
    }

    pub fn enable_peer_access(&self, peer: &Self) -> Result<(), DriverError> {
        let _current = self.context.enter()?;
        let status = unsafe { (self.context.driver.ctx_enable_peer_access)(peer.context.raw(), 0) };
        if status == HIP_ERROR_PEER_ACCESS_ALREADY_ENABLED {
            return Ok(());
        }
        self.context.driver.check(status, "enable peer access")
    }

    pub fn supports_graph_batch_mem_op(&self) -> bool {
        self.context.driver.graph_add_batch_mem_op_node.is_some()
            && self
                .context
                .driver
                .graph_exec_batch_mem_op_node_set_params
                .is_some()
    }

    pub fn supports_stream_mem_op(&self) -> bool {
        self.context.driver.stream_batch_mem_op.is_some()
            || self.context.driver.enqueue.stream_values()
    }

    pub fn create_stream(&self) -> Result<PeerStream, DriverError> {
        let _current = self.context.enter()?;
        let mut raw = std::ptr::null_mut();
        unsafe {
            self.context.driver.check(
                (self.context.driver.stream_create)(&mut raw, HIP_STREAM_NON_BLOCKING),
                "peer stream creation",
            )?;
        }
        Ok(PeerStream {
            raw,
            context: self.context.clone(),
        })
    }

    pub fn create_event(&self, timed: bool) -> Result<PeerEvent, DriverError> {
        let _current = self.context.enter()?;
        let mut raw = std::ptr::null_mut();
        let flags = if timed {
            HIP_EVENT_BLOCKING_SYNC
        } else {
            HIP_EVENT_BLOCKING_SYNC | HIP_EVENT_DISABLE_TIMING
        };
        unsafe {
            self.context.driver.check(
                (self.context.driver.event_create)(&mut raw, flags),
                "peer event creation",
            )?;
        }
        Ok(PeerEvent {
            raw,
            context: self.context.clone(),
        })
    }

    pub fn free_memory_bytes(&self) -> Result<usize, DriverError> {
        let _current = self.context.enter()?;
        let mut free = 0usize;
        let mut total = 0usize;
        unsafe {
            self.context.driver.check(
                (self.context.driver.memory_info)(&mut free, &mut total),
                "peer device memory info",
            )?;
        }
        Ok(free)
    }

    pub fn alloc_device(&self, bytes: usize) -> Result<PeerDeviceBuffer, DriverError> {
        let _current = self.context.enter()?;
        let _changing = self.context.changing_memory();
        let mut ptr = 0u64;
        unsafe {
            self.context.driver.check(
                (self.context.driver.allocate)(&mut ptr, bytes.max(1)),
                "peer device allocation",
            )?;
        }
        Ok(PeerDeviceBuffer {
            ptr,
            bytes,
            context: self.context.clone(),
        })
    }

    pub fn alloc_portable_mapped(&self, bytes: usize) -> Result<PortableMapped, DriverError> {
        self.alloc_portable_mapped_flags(bytes, HIP_HOST_MALLOC_PORTABLE_MAPPED_COHERENT)
    }

    pub fn alloc_portable_mapped_write_combined(
        &self,
        bytes: usize,
    ) -> Result<PortableMapped, DriverError> {
        self.alloc_portable_mapped_flags(bytes, HIP_HOST_MALLOC_PORTABLE_MAPPED_WC)
    }

    pub fn host_numa_node(&self) -> Option<u32> {
        let ord = self.context.ordinal();
        if let Ok(n) = self
            .context
            .driver
            .attribute(HIP_DEVICE_ATTRIBUTE_HOST_NUMA_ID, ord)
        {
            if let Ok(node) = u32::try_from(n) {
                return Some(node);
            }
        }
        #[cfg(target_os = "linux")]
        {
            const PCI_BUS_ID: c_int = 67;
            const PCI_DEVICE_ID: c_int = 68;
            const PCI_DOMAIN_ID: c_int = 69;
            let domain = self.context.driver.attribute(PCI_DOMAIN_ID, ord).ok()?;
            let bus = self.context.driver.attribute(PCI_BUS_ID, ord).ok()?;
            let dev = self.context.driver.attribute(PCI_DEVICE_ID, ord).ok()?;
            let path = format!(
                "/sys/bus/pci/devices/{:04x}:{:02x}:{:02x}.0/numa_node",
                domain as u32, bus as u32, dev as u32
            );
            let text = std::fs::read_to_string(path).ok()?;
            let parsed: i32 = text.trim().parse().ok()?;
            return u32::try_from(parsed).ok();
        }
        #[cfg(not(target_os = "linux"))]
        {
            None
        }
    }

    fn alloc_portable_mapped_flags(
        &self,
        bytes: usize,
        flags: c_uint,
    ) -> Result<PortableMapped, DriverError> {
        let _current = self.context.enter()?;
        let _changing = self.context.changing_memory();
        let alloc_bytes = bytes.max(1);
        if flags == HIP_HOST_MALLOC_PORTABLE_MAPPED_COHERENT {
            if let Some(mapping) =
                seismic_memory::SharedHostMapping::allocate(alloc_bytes, self.host_numa_node())
            {
                let ptr = mapping.as_ptr();
                let map_len = mapping.mapped_len();
                let reg = unsafe {
                    self.context.driver.check(
                        (self.context.driver.host_register)(
                            ptr.cast(),
                            map_len,
                            HIP_HOST_REGISTER_PORTABLE_MAPPED,
                        ),
                        "portable mapped host register",
                    )
                };
                match reg {
                    Ok(()) => {
                        return Ok(PortableMapped {
                            host: ptr,
                            bytes: alloc_bytes,
                            peer_views: Mutex::new(Vec::new()),
                            backing: PortableMappedBacking::SharedRegistered(mapping),
                            context: self.context.clone(),
                        });
                    }
                    Err(err) if is_non_terminal_host_register_error(err.code) => {
                        drop(mapping);
                    }
                    Err(err) => {
                        drop(mapping);
                        return Err(err);
                    }
                }
            }
        }
        let mut host = std::ptr::null_mut();
        unsafe {
            self.context.driver.check(
                (self.context.driver.host_alloc)(&mut host, alloc_bytes, flags),
                "portable mapped host allocation",
            )?;
            std::ptr::write_bytes(host.cast::<u8>(), 0, alloc_bytes);
        }
        Ok(PortableMapped {
            host: host.cast(),
            bytes: alloc_bytes,
            peer_views: Mutex::new(Vec::new()),
            backing: PortableMappedBacking::HipHostAlloc,
            context: self.context.clone(),
        })
    }

    /// Load an HSACO code object on this context (`hipModuleLoadData`).
    pub fn load_hsaco(&self, hsaco: &[u8]) -> Result<PeerModule, DriverError> {
        let _current = self.context.enter()?;
        let _changing = self.context.changing_memory();
        let mut raw = std::ptr::null_mut();
        unsafe {
            self.context.driver.check(
                (self.context.driver.module_load_data)(&mut raw, hsaco.as_ptr().cast()),
                "load HSACO module",
            )?;
        }
        Ok(PeerModule {
            raw,
            context: self.context.clone(),
        })
    }

    /// Compile HIP C++ `source` via HIPRTC for this device and load it.
    pub fn load_hip(&self, source: &str) -> Result<PeerModule, DriverError> {
        let gcn_arch = self
            .context
            .driver
            .gcn_arch_name(self.context.ordinal())?;
        let hsaco = crate::hiprtc::compile_named(source, "peer.hip", &gcn_arch, &[]).map_err(
            |error| DriverError {
                operation: "compile peer HIP module",
                code: 0,
                description: error.to_string(),
            },
        )?;
        self.load_hsaco(&hsaco.image)
    }

    pub fn memcpy_peer_async(
        &self,
        dst_ptr: u64,
        dst_ctx: &Self,
        src_ptr: u64,
        src_ctx: &Self,
        bytes: usize,
        stream: impl Into<PeerStreamRef>,
    ) -> Result<(), DriverError> {
        if bytes == 0 {
            return Ok(());
        }
        let stream = stream.into();
        let _current = self.context.enter()?;
        let status = unsafe {
            self.context.enqueue().memcpy_peer_async(
                dst_ptr,
                dst_ctx.context.ordinal(),
                src_ptr,
                src_ctx.context.ordinal(),
                bytes,
                stream.raw,
            )
        };
        self.context.driver.check(status, "asynchronous peer copy")
    }

    /// # Safety
    /// `dst_host` must point to at least `bytes` valid writable host bytes
    /// that remain live until `stream` completes.
    pub unsafe fn memcpy_dtoh_async(
        &self,
        dst_host: *mut u8,
        src_dev: u64,
        bytes: usize,
        stream: impl Into<PeerStreamRef>,
    ) -> Result<(), DriverError> {
        if bytes == 0 {
            return Ok(());
        }
        let stream = stream.into();
        let _current = self.context.enter()?;
        let status = unsafe {
            self.context
                .enqueue()
                .download_async(dst_host.cast(), src_dev, bytes, stream.raw)
        };
        self.context.driver.check(status, "asynchronous DtoH copy")
    }

    /// # Safety
    /// `src_host` must point to at least `bytes` valid readable host bytes
    /// that remain live until `stream` completes.
    pub unsafe fn memcpy_htod_async(
        &self,
        dst_dev: u64,
        src_host: *const u8,
        bytes: usize,
        stream: impl Into<PeerStreamRef>,
    ) -> Result<(), DriverError> {
        if bytes == 0 {
            return Ok(());
        }
        let stream = stream.into();
        let _current = self.context.enter()?;
        let status = unsafe {
            self.context
                .enqueue()
                .upload_async(dst_dev, src_host.cast(), bytes, stream.raw)
        };
        self.context.driver.check(status, "asynchronous HtoD copy")
    }

    pub fn memcpy_dtod_async(
        &self,
        dst_dev: u64,
        src_dev: u64,
        bytes: usize,
        stream: impl Into<PeerStreamRef>,
    ) -> Result<(), DriverError> {
        if bytes == 0 {
            return Ok(());
        }
        let stream = stream.into();
        let _current = self.context.enter()?;
        let status = unsafe {
            self.context
                .enqueue()
                .memcpy_device_async(dst_dev, src_dev, bytes, stream.raw)
        };
        self.context.driver.check(status, "asynchronous DtoD copy")
    }

    pub fn upload_sync(&self, dst_dev: u64, bytes: &[u8]) -> Result<(), DriverError> {
        crate::driver::upload(&self.context, dst_dev, bytes)
    }

    pub fn download_sync(&self, src_dev: u64, bytes: &mut [u8]) -> Result<(), DriverError> {
        crate::driver::download(&self.context, src_dev, bytes)
    }

    pub fn stream_batch_mem_op(
        &self,
        stream: impl Into<PeerStreamRef>,
        ops: &[(BatchOpKind, u64, u32)],
    ) -> Result<(), DriverError> {
        if ops.is_empty() {
            return Ok(());
        }
        let stream = stream.into();
        let _current = self.context.enter()?;
        if let Some(batch_fn) = self.context.driver.stream_batch_mem_op {
            let mut raw_ops: Vec<StreamMemOp> = ops
                .iter()
                .map(|&(kind, addr, val)| kind.to_raw(addr, val))
                .collect();
            let count = c_uint::try_from(raw_ops.len()).map_err(|_| DriverError {
                operation: "stream batch mem op",
                code: 0,
                description: "batch mem op count exceeds u32".into(),
            })?;
            let status = unsafe { batch_fn(stream.raw, count, raw_ops.as_mut_ptr(), 0) };
            return self.context.driver.check(status, "stream batch mem op");
        }
        if !self.context.driver.enqueue.stream_values() {
            return Err(DriverError {
                operation: "stream mem op",
                code: 0,
                description: "HIP runtime lacks stream memory operations".into(),
            });
        }
        for &(kind, addr, val) in ops {
            let status = match kind {
                BatchOpKind::WaitGeq => unsafe {
                    self.context
                        .enqueue()
                        .wait_value_32(stream.raw, addr, val, 0)
                },
                BatchOpKind::WaitEq => unsafe {
                    self.context
                        .enqueue()
                        .wait_value_32(stream.raw, addr, val, 1)
                },
                BatchOpKind::Write => unsafe {
                    self.context
                        .enqueue()
                        .write_value_32(stream.raw, addr, val, 0)
                },
            };
            let Some(code) = status else {
                return Err(DriverError {
                    operation: "stream mem op",
                    code: 0,
                    description: "HIP runtime lacks stream memory operations".into(),
                });
            };
            self.context.driver.check(code, "stream mem op")?;
        }
        Ok(())
    }

    pub fn event_record(
        &self,
        event: &PeerEvent,
        stream: impl Into<PeerStreamRef>,
    ) -> Result<(), DriverError> {
        let stream = stream.into();
        let _current = self.context.enter()?;
        let status = unsafe { self.context.enqueue().event_record(event.raw, stream.raw) };
        self.context.driver.check(status, "event record")
    }

    pub fn stream_wait_event(
        &self,
        stream: impl Into<PeerStreamRef>,
        event: &PeerEvent,
    ) -> Result<(), DriverError> {
        let stream = stream.into();
        let _current = self.context.enter()?;
        let status = unsafe { self.context.enqueue().stream_wait_event(stream.raw, event.raw) };
        self.context.driver.check(status, "stream wait event")
    }

    pub fn event_synchronize(&self, event: &PeerEvent) -> Result<(), DriverError> {
        let _current = self.context.enter()?;
        let status = unsafe { (self.context.driver.event_synchronize)(event.raw) };
        self.context.driver.check(status, "event synchronize")
    }

    pub fn event_elapsed_seconds(
        &self,
        start: &PeerEvent,
        end: &PeerEvent,
    ) -> Result<f64, DriverError> {
        let _current = self.context.enter()?;
        let mut ms = 0.0f32;
        let status =
            unsafe { (self.context.driver.event_elapsed_time)(&mut ms, start.raw, end.raw) };
        self.context.driver.check(status, "event elapsed time")?;
        Ok(f64::from(ms) * 1e-3)
    }

    pub fn stream_synchronize(&self, stream: impl Into<PeerStreamRef>) -> Result<(), DriverError> {
        let stream = stream.into();
        self.context.synchronize(stream.raw, "peer stream synchronize")
    }

    /// # Safety
    /// `params` must match the ABI of `func` and all referenced device pointers
    /// must remain valid until `stream` completes.
    pub unsafe fn launch_kernel(
        &self,
        func: &PeerFunction,
        grid: [u32; 3],
        block: [u32; 3],
        shared_bytes: u32,
        stream: impl Into<PeerStreamRef>,
        params: &mut [*mut c_void],
    ) -> Result<(), DriverError> {
        let stream = stream.into();
        let _current = self.context.enter()?;
        let status = unsafe {
            self.context.enqueue().launch(
                false,
                func.raw,
                grid,
                block,
                shared_bytes,
                stream.raw,
                params.as_mut_ptr(),
                std::ptr::null_mut(),
            )
        };
        self.context.driver.check(status, "peer kernel launch")
    }
}

#[derive(Clone, Copy, Debug)]
pub struct PeerStreamRef {
    raw: Handle,
}

unsafe impl Send for PeerStreamRef {}
unsafe impl Sync for PeerStreamRef {}

impl PeerStreamRef {
    /// # Safety
    /// `raw` must be a valid `hipStream_t` belonging to the target context.
    pub unsafe fn from_raw(raw: *mut c_void) -> Self {
        Self { raw }
    }

    pub fn raw(self) -> *mut c_void {
        self.raw
    }
}

impl From<&PeerStream> for PeerStreamRef {
    fn from(stream: &PeerStream) -> Self {
        Self { raw: stream.raw }
    }
}

pub struct PeerStream {
    raw: Handle,
    context: Arc<Context>,
}

unsafe impl Send for PeerStream {}
unsafe impl Sync for PeerStream {}

impl Drop for PeerStream {
    fn drop(&mut self) {
        if let Ok(_current) = self.context.enter() {
            unsafe {
                (self.context.driver.stream_destroy)(self.raw);
            }
        }
    }
}

pub struct PeerEvent {
    raw: Handle,
    context: Arc<Context>,
}

unsafe impl Send for PeerEvent {}
unsafe impl Sync for PeerEvent {}

impl Drop for PeerEvent {
    fn drop(&mut self) {
        if let Ok(_current) = self.context.enter() {
            unsafe {
                (self.context.driver.event_destroy)(self.raw);
            }
        }
    }
}

pub struct PeerDeviceBuffer {
    ptr: u64,
    bytes: usize,
    context: Arc<Context>,
}

unsafe impl Send for PeerDeviceBuffer {}
unsafe impl Sync for PeerDeviceBuffer {}

impl PeerDeviceBuffer {
    pub fn device_ptr(&self) -> u64 {
        self.ptr
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }
}

impl Drop for PeerDeviceBuffer {
    fn drop(&mut self) {
        if let Ok(_current) = self.context.enter() {
            let _changing = self.context.changing_memory();
            unsafe {
                (self.context.driver.free)(self.ptr as *mut c_void);
            }
        }
    }
}

pub struct PortableMapped {
    host: *mut u8,
    bytes: usize,
    peer_views: Mutex<Vec<PeerMappedView>>,
    backing: PortableMappedBacking,
    context: Arc<Context>,
}

unsafe impl Send for PortableMapped {}
unsafe impl Sync for PortableMapped {}

impl PortableMapped {
    pub fn host_ptr(&self) -> *mut u8 {
        self.host
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }

    pub fn has_local_peer_mapping(&self) -> bool {
        matches!(self.backing, PortableMappedBacking::SharedRegistered(_))
    }

    pub fn device_pointer_for(&self, ctx: &PeerContext) -> Result<u64, DriverError> {
        if ctx.context.raw() != self.context.raw() {
            if let PortableMappedBacking::SharedRegistered(ref mapping) = self.backing {
                let target_raw = ctx.context.raw() as usize;
                let mut views = self
                    .peer_views
                    .lock()
                    .unwrap_or_else(std::sync::PoisonError::into_inner);
                if let Some(existing) = views.iter().find(|v| v.raw_ctx == target_raw) {
                    return Ok(existing.dev_ptr);
                }
                let view = mapping.map_alias().ok_or_else(|| DriverError {
                    operation: "peer shared host alias",
                    code: 0,
                    description: "failed to map shared host memory alias for peer HIP context"
                        .into(),
                })?;
                let _current = ctx.context.enter()?;
                let _changing = ctx.context.changing_memory();
                let view_ptr = view.as_ptr();
                let view_len = view.mapped_len();
                unsafe {
                    ctx.context.driver.check(
                        (ctx.context.driver.host_register)(
                            view_ptr.cast(),
                            view_len,
                            HIP_HOST_REGISTER_MAPPED,
                        ),
                        "peer local mapped host register",
                    )?;
                }
                let mut dev_ptr = 0u64;
                let dev_res = unsafe {
                    ctx.context.driver.check(
                        (ctx.context.driver.host_device_pointer)(
                            &mut dev_ptr,
                            view_ptr.cast(),
                            0,
                        ),
                        "peer local mapped device pointer",
                    )
                };
                if let Err(err) = dev_res {
                    let mut view = Some(view);
                    let unmapped = teardown_mmap_registered(
                        || unsafe {
                            ctx.context
                                .driver
                                .check(
                                    (ctx.context.driver.host_unregister)(view_ptr.cast()),
                                    "peer host unregister rollback",
                                )
                                .is_ok()
                        },
                        || {
                            drop(view.take());
                        },
                    );
                    if !unmapped {
                        if let Some(retained) = view.take() {
                            retained.quarantine();
                        }
                    }
                    return Err(err);
                }
                views.push(PeerMappedView {
                    raw_ctx: target_raw,
                    dev_ptr,
                    view: Some(view),
                    context: ctx.context.clone(),
                });
                return Ok(dev_ptr);
            }
        }
        let _current = ctx.context.enter()?;
        let mut dev_ptr = 0u64;
        unsafe {
            ctx.context.driver.check(
                (ctx.context.driver.host_device_pointer)(&mut dev_ptr, self.host.cast(), 0),
                "portable mapped device pointer",
            )?;
        }
        Ok(dev_ptr)
    }
}

impl Drop for PortableMapped {
    fn drop(&mut self) {
        self.peer_views
            .get_mut()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clear();
        match std::mem::replace(&mut self.backing, PortableMappedBacking::Quarantined) {
            PortableMappedBacking::HipHostAlloc => {
                if let Ok(_current) = self.context.enter() {
                    let _changing = self.context.changing_memory();
                    unsafe {
                        (self.context.driver.free_host)(self.host.cast());
                    }
                }
            }
            PortableMappedBacking::SharedRegistered(mapping) => {
                let host = self.host;
                let driver = &self.context.driver;
                let context = &self.context;
                let mut mapping = Some(mapping);
                let unmapped = teardown_mmap_registered(
                    || {
                        let Ok(_current) = context.enter() else {
                            return false;
                        };
                        let _changing = context.changing_memory();
                        unsafe {
                            driver
                                .check((driver.host_unregister)(host.cast()), "host unregister")
                                .is_ok()
                        }
                    },
                    || {
                        drop(mapping.take());
                    },
                );
                if !unmapped {
                    if let Some(retained) = mapping.take() {
                        retained.quarantine();
                    }
                }
            }
            PortableMappedBacking::Quarantined => {}
        }
    }
}

pub struct PeerModule {
    raw: Handle,
    context: Arc<Context>,
}

unsafe impl Send for PeerModule {}
unsafe impl Sync for PeerModule {}

impl PeerModule {
    pub fn function(&self, name: &str) -> Result<PeerFunction, DriverError> {
        let cname = CString::new(name).map_err(|_| DriverError {
            operation: "module function",
            code: 0,
            description: "function name contains interior NUL".into(),
        })?;
        let _current = self.context.enter()?;
        let mut raw = std::ptr::null_mut();
        unsafe {
            self.context.driver.check(
                (self.context.driver.module_function)(&mut raw, self.raw, cname.as_ptr()),
                "module function",
            )?;
        }
        Ok(PeerFunction { raw })
    }
}

impl Drop for PeerModule {
    fn drop(&mut self) {
        if let Ok(_current) = self.context.enter() {
            let _changing = self.context.changing_memory();
            unsafe {
                (self.context.driver.module_unload)(self.raw);
            }
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct PeerFunction {
    raw: Handle,
}

impl PeerFunction {
    pub(crate) fn raw(self) -> Handle {
        self.raw
    }
}

unsafe impl Send for PeerFunction {}
unsafe impl Sync for PeerFunction {}

#[derive(Clone, Copy)]
pub struct PeerGraphNode {
    raw: Handle,
}

unsafe impl Send for PeerGraphNode {}
unsafe impl Sync for PeerGraphNode {}

pub struct PeerGraph {
    raw: Handle,
    tail: Option<Handle>,
    context: Arc<Context>,
}

unsafe impl Send for PeerGraph {}
unsafe impl Sync for PeerGraph {}

impl PeerGraph {
    pub fn new(ctx: &PeerContext) -> Result<Self, DriverError> {
        let create = ctx.context.driver.graph_create.ok_or_else(|| DriverError {
            operation: "peer graph creation",
            code: 0,
            description: "HIP runtime lacks hipGraphCreate".into(),
        })?;
        let _current = ctx.context.enter()?;
        let mut raw = std::ptr::null_mut();
        unsafe {
            ctx.context
                .driver
                .check(create(&mut raw, 0), "peer graph creation")?;
        }
        Ok(Self {
            raw,
            tail: None,
            context: ctx.context.clone(),
        })
    }

    fn deps(&self) -> (*const Handle, usize) {
        match &self.tail {
            Some(prev) => (prev as *const Handle, 1),
            None => (std::ptr::null(), 0),
        }
    }

    /// # Safety
    /// `params` must match the ABI of `func`.
    pub unsafe fn add_kernel_node(
        &mut self,
        func: &PeerFunction,
        grid: [u32; 3],
        block: [u32; 3],
        shared_bytes: u32,
        params: &mut [*mut c_void],
    ) -> Result<PeerGraphNode, DriverError> {
        let add = self
            .context
            .driver
            .graph_add_kernel_node
            .ok_or_else(|| DriverError {
                operation: "peer graph kernel node",
                code: 0,
                description: "HIP runtime lacks hipGraphAddKernelNode".into(),
            })?;
        let _current = self.context.enter()?;
        let (deps_ptr, deps_len) = self.deps();
        let node_params = KernelNodeParams {
            block,
            extra: std::ptr::null_mut(),
            function: func.raw,
            grid,
            parameters: params.as_mut_ptr(),
            shared_bytes,
        };
        let mut raw = std::ptr::null_mut();
        unsafe {
            self.context.driver.check(
                add(&mut raw, self.raw, deps_ptr, deps_len, &node_params),
                "peer graph kernel node",
            )?;
        }
        self.tail = Some(raw);
        Ok(PeerGraphNode { raw })
    }

    pub fn add_batch_mem_op_node(
        &mut self,
        ops: &[(BatchOpKind, u64, u32)],
    ) -> Result<PeerGraphNode, DriverError> {
        let add = self
            .context
            .driver
            .graph_add_batch_mem_op_node
            .ok_or_else(|| DriverError {
                operation: "peer graph batch mem op node",
                code: 0,
                description: "HIP runtime lacks hipGraphAddBatchMemOpNode".into(),
            })?;
        let _current = self.context.enter()?;
        let (deps_ptr, deps_len) = self.deps();
        let mut raw_ops: Vec<StreamMemOp> = ops
            .iter()
            .map(|&(kind, addr, val)| kind.to_raw(addr, val))
            .collect();
        let count = c_uint::try_from(raw_ops.len()).map_err(|_| DriverError {
            operation: "peer graph batch mem op node",
            code: 0,
            description: "batch mem op count exceeds u32".into(),
        })?;
        let node_params = BatchMemOpNodeParams {
            context: self.context.raw(),
            count,
            operations: raw_ops.as_mut_ptr(),
            flags: 0,
        };
        let mut raw = std::ptr::null_mut();
        unsafe {
            self.context.driver.check(
                add(&mut raw, self.raw, deps_ptr, deps_len, &node_params),
                "peer graph batch mem op node",
            )?;
        }
        self.tail = Some(raw);
        Ok(PeerGraphNode { raw })
    }

    fn add_memcpy_node(
        &mut self,
        operation: &'static str,
        params: &Memcpy1DParams,
    ) -> Result<PeerGraphNode, DriverError> {
        let add = self
            .context
            .driver
            .graph_add_memcpy_node_1d
            .ok_or_else(|| DriverError {
                operation,
                code: 0,
                description: "HIP runtime lacks hipGraphAddMemcpyNode1D".into(),
            })?;
        let _current = self.context.enter()?;
        let (deps_ptr, deps_len) = self.deps();
        let mut raw = std::ptr::null_mut();
        unsafe {
            self.context.driver.check(
                add(
                    &mut raw,
                    self.raw,
                    deps_ptr,
                    deps_len,
                    params.dst,
                    params.src,
                    params.bytes,
                    params.kind,
                ),
                operation,
            )?;
        }
        self.tail = Some(raw);
        Ok(PeerGraphNode { raw })
    }

    /// # Safety
    /// `dst_host` and `src_dev` must remain valid across all replays.
    pub unsafe fn add_memcpy_dtoh_node(
        &mut self,
        dst_host: *mut u8,
        src_dev: u64,
        bytes: usize,
    ) -> Result<PeerGraphNode, DriverError> {
        let params = Memcpy1DParams::device_to_host(dst_host, src_dev, bytes);
        self.add_memcpy_node("peer graph memcpy DtoH node", &params)
    }

    /// # Safety
    /// `dst_dev` and `src_host` must remain valid across all replays.
    pub unsafe fn add_memcpy_htod_node(
        &mut self,
        dst_dev: u64,
        src_host: *const u8,
        bytes: usize,
    ) -> Result<PeerGraphNode, DriverError> {
        let params = Memcpy1DParams::host_to_device(dst_dev, src_host, bytes);
        self.add_memcpy_node("peer graph memcpy HtoD node", &params)
    }

    pub fn add_event_record_node(&mut self, event: &PeerEvent) -> Result<PeerGraphNode, DriverError> {
        let add = self
            .context
            .driver
            .graph_add_event_record_node
            .ok_or_else(|| DriverError {
                operation: "peer graph event record node",
                code: 0,
                description: "HIP runtime lacks hipGraphAddEventRecordNode".into(),
            })?;
        let _current = self.context.enter()?;
        let (deps_ptr, deps_len) = self.deps();
        let mut raw = std::ptr::null_mut();
        unsafe {
            self.context.driver.check(
                add(&mut raw, self.raw, deps_ptr, deps_len, event.raw),
                "peer graph event record node",
            )?;
        }
        self.tail = Some(raw);
        Ok(PeerGraphNode { raw })
    }

    pub fn add_event_wait_node(&mut self, event: &PeerEvent) -> Result<PeerGraphNode, DriverError> {
        let add = self
            .context
            .driver
            .graph_add_event_wait_node
            .ok_or_else(|| DriverError {
                operation: "peer graph event wait node",
                code: 0,
                description: "HIP runtime lacks hipGraphAddEventWaitNode".into(),
            })?;
        let _current = self.context.enter()?;
        let (deps_ptr, deps_len) = self.deps();
        let mut raw = std::ptr::null_mut();
        unsafe {
            self.context.driver.check(
                add(&mut raw, self.raw, deps_ptr, deps_len, event.raw),
                "peer graph event wait node",
            )?;
        }
        self.tail = Some(raw);
        Ok(PeerGraphNode { raw })
    }

    pub fn instantiate(&self) -> Result<PeerGraphExec, DriverError> {
        let instantiate = self
            .context
            .driver
            .graph_instantiate
            .ok_or_else(|| DriverError {
                operation: "peer graph instantiation",
                code: 0,
                description: "HIP runtime lacks hipGraphInstantiateWithFlags".into(),
            })?;
        let _current = self.context.enter()?;
        let _changing = self.context.changing_memory();
        let mut raw = std::ptr::null_mut();
        unsafe {
            self.context.driver.check(
                instantiate(&mut raw, self.raw, 0),
                "peer graph instantiation",
            )?;
        }
        Ok(PeerGraphExec {
            raw,
            context: self.context.clone(),
        })
    }
}

impl Drop for PeerGraph {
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

pub struct PeerGraphExec {
    raw: Handle,
    context: Arc<Context>,
}

unsafe impl Send for PeerGraphExec {}
unsafe impl Sync for PeerGraphExec {}

impl PeerGraphExec {
    pub fn upload(&self, stream: &PeerStream) -> Result<(), DriverError> {
        let Some(upload) = self.context.driver.graph_upload else {
            return Ok(());
        };
        let _current = self.context.enter()?;
        unsafe {
            self.context
                .driver
                .check(upload(self.raw, stream.raw), "peer graph upload")
        }
    }

    pub fn set_batch_mem_op_node(
        &self,
        node: PeerGraphNode,
        ops: &[(BatchOpKind, u64, u32)],
    ) -> Result<(), DriverError> {
        let set = self
            .context
            .driver
            .graph_exec_batch_mem_op_node_set_params
            .ok_or_else(|| DriverError {
                operation: "peer graph batch mem op update",
                code: 0,
                description: "HIP runtime lacks hipGraphExecBatchMemOpNodeSetParams".into(),
            })?;
        let _current = self.context.enter()?;
        let mut raw_ops: Vec<StreamMemOp> = ops
            .iter()
            .map(|&(kind, addr, val)| kind.to_raw(addr, val))
            .collect();
        let count = c_uint::try_from(raw_ops.len()).map_err(|_| DriverError {
            operation: "peer graph batch mem op update",
            code: 0,
            description: "batch mem op count exceeds u32".into(),
        })?;
        let node_params = BatchMemOpNodeParams {
            context: self.context.raw(),
            count,
            operations: raw_ops.as_mut_ptr(),
            flags: 0,
        };
        unsafe {
            self.context.driver.check(
                set(self.raw, node.raw, &node_params),
                "peer graph batch mem op update",
            )
        }
    }

    /// # Safety
    /// `params` must match the ABI of `func`.
    pub unsafe fn set_kernel_node(
        &self,
        node: PeerGraphNode,
        func: &PeerFunction,
        grid: [u32; 3],
        block: [u32; 3],
        shared_bytes: u32,
        params: &mut [*mut c_void],
    ) -> Result<(), DriverError> {
        let set = self
            .context
            .driver
            .graph_exec_kernel_node_set_params
            .ok_or_else(|| DriverError {
                operation: "peer graph kernel node update",
                code: 0,
                description: "HIP runtime lacks hipGraphExecKernelNodeSetParams".into(),
            })?;
        let _current = self.context.enter()?;
        let node_params = KernelNodeParams {
            block,
            extra: std::ptr::null_mut(),
            function: func.raw,
            grid,
            parameters: params.as_mut_ptr(),
            shared_bytes,
        };
        unsafe {
            self.context.driver.check(
                set(self.raw, node.raw, &node_params),
                "peer graph kernel node update",
            )
        }
    }

    pub fn launch(&self, stream: &PeerStream) -> Result<(), DriverError> {
        let _current = self.context.enter()?;
        let Some(status) = (unsafe { self.context.enqueue().graph_launch(self.raw, stream.raw) })
        else {
            return Err(DriverError {
                operation: "peer graph launch",
                code: 0,
                description: "HIP runtime lacks hipGraphLaunch".into(),
            });
        };
        self.context.driver.check(status, "peer graph launch")
    }
}

impl Drop for PeerGraphExec {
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

#[cfg(test)]
mod tests {
    use super::teardown_mmap_registered;

    #[test]
    fn mmap_registered_teardown_quarantines_mapping_on_unregister_failure() {
        let mut unmapped = false;
        assert!(!teardown_mmap_registered(|| false, || {
            unmapped = true;
        }));
        assert!(!unmapped);
        assert!(teardown_mmap_registered(|| true, || {
            unmapped = true;
        }));
        assert!(unmapped);
    }
}
