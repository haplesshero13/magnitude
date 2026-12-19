//! HIP execution of the core-owned command vocabulary.

use crate::blocks::Blocks;
use crate::buffer::Buffer;
use crate::command::{CompiledKernel, LaunchFrame};
use crate::driver::{Context, Driver, DriverError, Event, HostMapped, PinnedUpload, Stream};
use crate::{Hip, HipLaunchMode};
use seismic_compiler::errors::{ExecutionError, RefusalReading, TargetError};
use seismic_compiler::executable::{
    CompiledBufferView, CompiledLocalClassTotals, CompiledLocalLayout, DeviceService,
    ExecutableAllocationId, ExecutableCommand, ExecutableKernelId, ExecutionEnvironment,
    KernelAbiBindings, NativeExecution, NativeExecutor, NativeSubmission, RuntimeBuffer,
};
use seismic_ir::physical_target::{KernelAbiAllocationRole, KernelWordValues, LocalWordValues};
use seismic_ir::schedule::{AnyScalarSlot, FillValue};
use seismic_lang::expr::compiled::InvocationValues;
use seismic_memory::entry::{Entry, Store};
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

pub struct HostGatedDrainGuard<'a>(#[allow(dead_code)] crate::driver::ChangingMemoryGuard<'a>);

pub(crate) struct EventPool {
    timed: Mutex<Vec<Event>>,
    sync: Mutex<Vec<Event>>,
    stream_sync: Mutex<StreamSyncPool>,
    deferred_destroy: Mutex<Vec<Event>>,
}

#[derive(Default)]
struct StreamSyncPool {
    ready: Vec<Event>,
    in_flight: Vec<Event>,
}

const MAX_POOLED_EVENTS: usize = 512;
const PREWARM_SYNC_EVENTS: usize = 256;
const PREWARM_STREAM_SYNC_EVENTS: usize = 256;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PooledEventKind {
    Timed,
    Sync,
    StreamSync,
}

pub struct PooledEvent {
    event: Option<Event>,
    pool: Arc<EventPool>,
    kind: PooledEventKind,
    recycle: AtomicBool,
}

impl PooledEvent {
    pub(crate) fn disable_recycle(&self) {
        self.recycle.store(false, Ordering::Relaxed);
    }
}

impl std::ops::Deref for PooledEvent {
    type Target = Event;
    fn deref(&self) -> &Self::Target {
        self.event
            .as_ref()
            .expect("PooledEvent holds its Event until Drop")
    }
}

impl Drop for PooledEvent {
    fn drop(&mut self) {
        if let Some(event) = self.event.take() {
            if !self.recycle.load(Ordering::Relaxed) {
                self.pool.defer_or_drop(event);
                return;
            }
            match self.kind {
                PooledEventKind::Timed => self.pool.release_timed(event),
                PooledEventKind::Sync => self.pool.release_sync(event),
                PooledEventKind::StreamSync => self.pool.release_stream_sync(event),
            }
        }
    }
}

impl EventPool {
    pub(crate) fn new(context: &Arc<Context>) -> Result<Self, DriverError> {
        let mut sync = Vec::with_capacity(PREWARM_SYNC_EVENTS);
        for _ in 0..PREWARM_SYNC_EVENTS {
            sync.push(Event::blocking_sync_only(context)?);
        }
        let mut ready = Vec::with_capacity(PREWARM_STREAM_SYNC_EVENTS);
        for _ in 0..PREWARM_STREAM_SYNC_EVENTS {
            ready.push(Event::sync_only(context)?);
        }
        Ok(Self {
            timed: Mutex::new(Vec::new()),
            sync: Mutex::new(sync),
            stream_sync: Mutex::new(StreamSyncPool {
                ready,
                in_flight: Vec::new(),
            }),
            deferred_destroy: Mutex::new(Vec::new()),
        })
    }

    fn defer_or_drop(&self, event: Event) {
        if event.context().has_active_host_gated_flight() {
            self.deferred_destroy
                .lock()
                .expect("HIP deferred event destroy lock")
                .push(event);
        } else {
            let drained = {
                let mut deferred = self
                    .deferred_destroy
                    .lock()
                    .expect("HIP deferred event destroy lock");
                if deferred.is_empty() {
                    Vec::new()
                } else {
                    std::mem::take(&mut *deferred)
                }
            };
            drop(event);
            drop(drained);
        }
    }

    fn drain_deferred_if_safe(&self, context: &Context) {
        if context.has_active_host_gated_flight() {
            return;
        }
        let drained = {
            let mut deferred = self
                .deferred_destroy
                .lock()
                .expect("HIP deferred event destroy lock");
            if deferred.is_empty() {
                return;
            }
            std::mem::take(&mut *deferred)
        };
        drop(drained);
    }

    pub(crate) fn acquire_timed(&self, context: &Arc<Context>) -> Result<Event, DriverError> {
        if let Some(event) = self.timed.lock().expect("HIP timed event pool lock").pop() {
            return Ok(event);
        }
        Event::new(context)
    }

    pub(crate) fn acquire_sync(&self, context: &Arc<Context>) -> Result<Event, DriverError> {
        if let Some(event) = self.sync.lock().expect("HIP sync event pool lock").pop() {
            return Ok(event);
        }
        Event::blocking_sync_only(context)
    }

    pub(crate) fn acquire_timed_pooled(
        self: &Arc<Self>,
        context: &Arc<Context>,
    ) -> Result<PooledEvent, DriverError> {
        let event = self.acquire_timed(context)?;
        Ok(PooledEvent {
            event: Some(event),
            pool: Arc::clone(self),
            kind: PooledEventKind::Timed,
            recycle: AtomicBool::new(true),
        })
    }

    pub(crate) fn acquire_sync_pooled(
        self: &Arc<Self>,
        context: &Arc<Context>,
    ) -> Result<PooledEvent, DriverError> {
        let event = self.acquire_sync(context)?;
        Ok(PooledEvent {
            event: Some(event),
            pool: Arc::clone(self),
            kind: PooledEventKind::Sync,
            recycle: AtomicBool::new(true),
        })
    }

    pub(crate) fn acquire_stream_sync(
        self: &Arc<Self>,
        context: &Arc<Context>,
    ) -> Result<PooledEvent, DriverError> {
        let mut reclaimed: Option<Event> = None;
        let mut overflow: Vec<Event> = Vec::new();
        {
            let mut pool = self
                .stream_sync
                .lock()
                .expect("HIP stream-sync event pool lock");
            if let Some(event) = pool.ready.pop() {
                reclaimed = Some(event);
            } else if !pool.in_flight.is_empty() {
                let mut idx = 0;
                while idx < pool.in_flight.len() {
                    if pool.in_flight[idx].query().unwrap_or(false) {
                        let event = pool.in_flight.swap_remove(idx);
                        if reclaimed.is_none() {
                            reclaimed = Some(event);
                        } else if pool.ready.len() < MAX_POOLED_EVENTS {
                            pool.ready.push(event);
                        } else {
                            overflow.push(event);
                        }
                    } else {
                        idx += 1;
                    }
                }
            }
        }
        for event in overflow {
            self.defer_or_drop(event);
        }
        let event = match reclaimed {
            Some(event) => event,
            None => Event::sync_only(context)?,
        };
        Ok(PooledEvent {
            event: Some(event),
            pool: Arc::clone(self),
            kind: PooledEventKind::StreamSync,
            recycle: AtomicBool::new(true),
        })
    }

    pub(crate) fn release_timed(&self, event: Event) {
        if !event.query().unwrap_or(false) {
            self.defer_or_drop(event);
            return;
        }
        let overflow = {
            let mut pool = self.timed.lock().expect("HIP timed event pool lock");
            if pool.len() < MAX_POOLED_EVENTS {
                pool.push(event);
                None
            } else {
                Some(event)
            }
        };
        if let Some(event) = overflow {
            self.defer_or_drop(event);
        }
    }

    pub(crate) fn release_sync(&self, event: Event) {
        if !event.query().unwrap_or(false) {
            self.defer_or_drop(event);
            return;
        }
        let overflow = {
            let mut pool = self.sync.lock().expect("HIP sync event pool lock");
            if pool.len() < MAX_POOLED_EVENTS {
                pool.push(event);
                None
            } else {
                Some(event)
            }
        };
        if let Some(event) = overflow {
            self.defer_or_drop(event);
        }
    }

    fn release_stream_sync(&self, event: Event) {
        let context = event.context().clone();
        let completed = event.query().unwrap_or(false);
        let overflow = {
            let mut pool = self
                .stream_sync
                .lock()
                .expect("HIP stream-sync event pool lock");
            if !completed {
                pool.in_flight.push(event);
                None
            } else if pool.ready.len() < MAX_POOLED_EVENTS {
                pool.ready.push(event);
                None
            } else {
                Some(event)
            }
        };
        if let Some(event) = overflow {
            self.defer_or_drop(event);
        } else {
            self.drain_deferred_if_safe(&context);
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NativeStream {
    Compute,
    Fill,
}

#[derive(Clone)]
pub struct HipStores {
    pub device: Arc<dyn Store>,
    pub host: Arc<dyn Store>,
}

#[derive(Clone)]
pub struct Device {
    context: Arc<Context>,
    stores: HipStores,
    stream: Arc<Stream>,
    fill: Arc<Stream>,
    blocks: Arc<Blocks>,
    graphs: Arc<crate::graph_cost::GraphPool>,
    events: Arc<EventPool>,
    placeholder: Arc<crate::direct::HostWord>,
    launch_limits: crate::profile::DeviceLaunchLimits,
    memory_is_host: bool,
    prefers_direct_prefill: bool,
    luid: Option<[u8; 8]>,
    gcn_arch: String,
    rocm_smi: Option<crate::rocm_smi::RocmSmiDevice>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MemoryInfo {
    pub free_bytes: u64,
    pub total_bytes: u64,
}

pub(crate) fn device_free(context: &Context) -> RefusalReading {
    memory_info(context).map_or(RefusalReading::Unread, |info| RefusalReading::DeviceFree {
        free: info.free_bytes,
        total: info.total_bytes,
    })
}

pub(crate) fn memory_info(context: &Context) -> Result<MemoryInfo, ExecutionError> {
    let _current = context.enter().map_err(submission_error)?;
    let driver = &context.driver;
    let (mut free, mut total) = (0usize, 0usize);
    unsafe {
        driver
            .check((driver.memory_info)(&mut free, &mut total), "memory info")
            .map_err(submission_error)?;
    }
    Ok(MemoryInfo {
        free_bytes: free as u64,
        total_bytes: total as u64,
    })
}

impl Device {
    pub fn open(ordinal: u32, stores: HipStores) -> Result<Self, TargetError> {
        let unavailable = |error: ExecutionError| TargetError::DeviceUnavailable(error.to_string());
        let driver = Driver::load()
            .map_err(|error| unavailable(ExecutionError::SubmissionFailed(error)))?;
        let ordinal_c = i32::try_from(ordinal).map_err(|_| {
            unavailable(ExecutionError::SubmissionFailed(
                "HIP device ordinal exceeds driver ABI".into(),
            ))
        })?;
        let context = Context::retain(driver, ordinal_c).map_err(opening_error)?;
        let stream = Stream::new(&context).map_err(opening_error)?;
        let fill = Stream::new(&context).map_err(opening_error)?;
        let blocks =
            Arc::new(Blocks::new(context.clone(), stores.device.own()).map_err(opening_error)?);
        let descriptor = crate::profile::describe(context.ordinal() as u32)?;
        if let Some(memory) =
            counted_driver_memory(&descriptor).map_err(unavailable)?
        {
            assert!(
                context.driver_memory.set(memory).is_ok(),
                "a context's driver memory is counted once, at its opening"
            );
        }
        let placeholder = Arc::new(
            crate::direct::HostWord::on(&context, &stores.host.own()).map_err(unavailable)?,
        );
        let graphs = Arc::new(crate::graph_cost::GraphPool::new(
            context.ordinal() as u32,
            stores.device.own(),
            context.clone(),
        ));
        let events = Arc::new(EventPool::new(&context).map_err(opening_error)?);
        let launch_limits =
            crate::profile::DeviceLaunchLimits::query(&context.driver, context.ordinal())?;
        let memory_is_host = descriptor.memory_is_host();
        let prefers_direct_prefill = descriptor.prefers_direct_prefill();
        let luid = descriptor.luid;
        let gcn_arch = descriptor.gcn_arch.clone();
        let rocm_smi = (!memory_is_host)
            .then(|| crate::rocm_smi::RocmSmiDevice::open_pci(descriptor.pci))
            .flatten();
        context.charge_own_to(stores.device.own());
        Ok(Self {
            context,
            stores,
            stream,
            fill,
            blocks,
            graphs,
            events,
            placeholder,
            launch_limits,
            memory_is_host,
            prefers_direct_prefill,
            luid,
            gcn_arch,
            rocm_smi,
        })
    }

    pub fn gcn_arch(&self) -> &str {
        &self.gcn_arch
    }

    pub fn memory_is_host(&self) -> bool {
        self.memory_is_host
    }

    pub fn prefers_direct_prefill(&self) -> bool {
        self.prefers_direct_prefill
    }

    pub fn luid(&self) -> Option<[u8; 8]> {
        self.luid
    }

    pub fn registered_host_bytes(&self) -> u64 {
        self.context.registered_host_bytes()
    }

    pub(crate) fn event_pool(&self) -> &Arc<EventPool> {
        &self.events
    }

    pub fn allocations_in_process_footprint(&self) -> bool {
        self.context.driver_memory.get().is_some()
    }

    pub fn ordinal(&self) -> u32 {
        self.context.ordinal() as u32
    }

    pub(crate) fn begin_host_gated_flight(&self) -> crate::driver::HostGatedFlightGuard {
        self.context.begin_host_gated_flight()
    }

    pub fn has_active_host_gated_flight(&self) -> bool {
        self.context.has_active_host_gated_flight()
    }

    pub fn has_changing_memory_pending(&self) -> bool {
        self.context.has_changing_memory_pending()
    }

    pub fn wait_for_changing_memory(&self) {
        self.context.wait_for_changing_memory();
    }

    pub fn drain_host_gated_flights(&self) -> HostGatedDrainGuard<'_> {
        HostGatedDrainGuard(self.context.changing_memory())
    }

    pub fn try_drain_host_gated_flights(&self) -> Option<HostGatedDrainGuard<'_>> {
        self.context
            .try_changing_memory()
            .map(HostGatedDrainGuard)
    }

    pub(crate) fn refusal_reading(&self) -> RefusalReading {
        device_free(&self.context)
    }

    pub(crate) fn classify_submission(&self, error: DriverError) -> ExecutionError {
        classify_driver_error(error, 0, || self.refusal_reading())
    }

    pub fn memory_info(&self) -> Result<MemoryInfo, ExecutionError> {
        let mut info = memory_info(&self.context)?;
        if let Some(sample) = self
            .rocm_smi
            .as_ref()
            .and_then(crate::rocm_smi::RocmSmiDevice::sample)
        {
            info.free_bytes = info.free_bytes.min(sample.free);
        }
        Ok(info)
    }

    pub fn allocate_device(
        &self,
        bytes: u64,
        alignment: u64,
        entry: &Arc<dyn Entry>,
    ) -> Result<Buffer, ExecutionError> {
        if alignment > 256 || !alignment.is_power_of_two() {
            panic!("prepared HIP allocation asks for unsupported alignment")
        }
        self.blocks
            .allocate(bytes, alignment, entry)
            .map(Buffer::device)
    }

    pub fn placeholder_word(&self) -> &crate::direct::HostWord {
        &self.placeholder
    }

    pub(crate) fn graphs(&self) -> &Arc<crate::graph_cost::GraphPool> {
        &self.graphs
    }

    pub fn set_graph_cost(&self, cost: seismic_compiler::graph_cost::GraphCost) {
        self.graphs.set_cost(cost);
    }

    pub(crate) fn resolved_graph_cost(&self) -> Option<seismic_compiler::graph_cost::GraphCost> {
        self.graphs.resolved_cost()
    }

    pub fn recorded_graph_bytes(&self) -> u64 {
        self.graphs.peak_bytes()
    }

    pub(crate) fn context(&self) -> &Arc<Context> {
        &self.context
    }

    pub(crate) fn launch_contract(
        &self,
        max_threads_per_block: u64,
    ) -> seismic_compiler::direct_launch::DirectLaunchContract {
        seismic_compiler::direct_launch::DirectLaunchContract {
            max_buffer_slots: None,
            max_grid: self.launch_limits.max_grid,
            workgroup: seismic_compiler::direct_launch::WorkgroupContract::Dynamic {
                max_size: self.launch_limits.max_block,
                max_threads: max_threads_per_block,
                max_shared_bytes: self.launch_limits.max_shared_bytes,
            },
            max_param_bytes: Some(self.launch_limits.max_param_bytes),
        }
    }

    pub(crate) fn stores(&self) -> &HipStores {
        &self.stores
    }

    pub(crate) fn stream(&self) -> &Arc<Stream> {
        &self.stream
    }

    pub fn compute_stream_raw(&self) -> *mut std::ffi::c_void {
        self.stream.raw()
    }

    pub(crate) fn native_stream(&self, which: NativeStream) -> &Arc<Stream> {
        match which {
            NativeStream::Compute => &self.stream,
            NativeStream::Fill => &self.fill,
        }
    }

    pub fn drain(&self) -> Result<(), ExecutionError> {
        self.stream.synchronize().map_err(submission_error)?;
        self.stream.synchronize_direct().map_err(submission_error)?;
        self.fill.synchronize().map_err(submission_error)?;
        self.fill.synchronize_direct().map_err(submission_error)
    }

    pub fn idle_streams(&self) -> Result<(bool, bool), ExecutionError> {
        Ok((
            self.stream.query().map_err(submission_error)?,
            self.fill.query().map_err(submission_error)?,
        ))
    }

    pub fn idle(&self) -> Result<bool, ExecutionError> {
        let (compute, fill) = self.idle_streams()?;
        Ok(compute && fill)
    }

    pub fn allocate_mapped(
        &self,
        bytes: u64,
        entry: &Arc<dyn Entry>,
    ) -> Result<Buffer, ExecutionError> {
        let bytes = usize::try_from(bytes).map_err(|_| {
            ExecutionError::AllocationFailed("HIP allocation exceeds host address space".into())
        })?;
        HostMapped::new(&self.context, entry, bytes).map(Buffer::mapped)
    }

    pub fn allocate_block(
        &self,
        kind: u32,
        bytes: u64,
        entry: &Arc<dyn Entry>,
        fill: seismic_memory::SlabFill,
    ) -> Result<Buffer, ExecutionError> {
        match kind {
            crate::topology::DEVICE_KIND => {
                self.blocks.allocate_block(bytes, entry, fill).map(Buffer::block)
            }
            crate::topology::PINNED_KIND => {
                if self.allocations_in_process_footprint()
                    && crate::driver::can_alloc_managed(&self.context).map_err(submission_error)?
                {
                    crate::driver::ManagedBlock::new(&self.context, entry, bytes)
                        .map(Buffer::managed)
                } else if self.allocations_in_process_footprint()
                    && crate::driver::can_create_host_node(&self.context)
                        .map_err(submission_error)?
                {
                    crate::driver::HostNodeBlock::new(&self.context, entry, bytes)
                        .map(Buffer::host_node)
                } else {
                    crate::registered::RegisteredBlock::new(&self.context, entry, bytes)
                        .map(Buffer::registered)
                }
            }
            kind => panic!("invariant violated: HIP has no memory kind {kind}"),
        }
    }
}

impl DeviceService<Hip> for Device {
    type Buffer = Buffer;
    type Writable = Buffer;

    fn allocate(
        &self,
        kind: u32,
        bytes: u64,
        alignment: u64,
        entry: &Arc<dyn Entry>,
    ) -> Result<Buffer, ExecutionError> {
        match kind {
            crate::topology::DEVICE_KIND => self.allocate_device(bytes, alignment, entry),
            crate::topology::PINNED_KIND => self.allocate_mapped(bytes, entry),
            kind => panic!("invariant violated: HIP has no memory kind {kind}"),
        }
    }

    fn write(&self, buffer: &Buffer, offset: u64, bytes: &[u8]) -> Result<(), ExecutionError> {
        let offset = usize::try_from(offset)
            .unwrap_or_else(|_| panic!("prepared HIP upload offset exceeds usize"));
        buffer
            .upload_at(offset, bytes)
            .map_err(|error| transfer_error(error, bytes.len() as u64, || device_free(&self.context)))
    }

    fn read(&self, buffer: &Buffer, offset: u64, into: &mut [u8]) -> Result<(), ExecutionError> {
        let offset = usize::try_from(offset)
            .unwrap_or_else(|_| panic!("prepared HIP download offset exceeds usize"));
        buffer
            .download_at(offset, into)
            .map_err(|error| transfer_error(error, into.len() as u64, || device_free(&self.context)))
    }

    fn buffer_len(&self, buffer: &Buffer) -> u64 {
        buffer.len()
    }

    fn host_address(&self, buffer: &Buffer) -> Option<std::ptr::NonNull<u8>> {
        buffer.host_address()
    }
}

pub struct Executor {
    device: Device,
}

impl Executor {
    pub fn new(device: Device) -> Self {
        Self { device }
    }
    pub fn device(&self) -> &Device {
        &self.device
    }
}

impl NativeExecutor<Hip> for Executor {
    type Handle = CompiledKernel;
    type Device = Device;
    type Submission = Submission;

    fn begin_submission(&self) -> Result<Self::Submission, ExecutionError> {
        Ok(Submission {
            device: self.device.clone(),
            in_flight_uploads: InFlightUploads::new(self.device.stream.clone()),
        })
    }
}

trait PendingStream {
    fn synchronize(&self) -> Result<(), DriverError>;
}

impl PendingStream for Arc<Stream> {
    fn synchronize(&self) -> Result<(), DriverError> {
        Stream::synchronize(self)
    }
}

struct InFlightUploads<S: PendingStream = Arc<Stream>, U = PinnedUpload> {
    stream: S,
    uploads: Vec<U>,
    enqueued: bool,
}

impl<S: PendingStream, U> InFlightUploads<S, U> {
    fn new(stream: S) -> Self {
        Self {
            stream,
            uploads: Vec::new(),
            enqueued: false,
        }
    }

    fn mark_enqueued(&mut self) {
        self.enqueued = true;
    }

    fn push(&mut self, upload: U) {
        self.enqueued = true;
        self.uploads.push(upload);
    }

    fn complete(&mut self) -> Result<(), ExecutionError> {
        self.stream
            .synchronize()
            .map_err(synchronization_error)?;
        self.uploads.clear();
        self.enqueued = false;
        Ok(())
    }
}

impl<S: PendingStream, U> Drop for InFlightUploads<S, U> {
    fn drop(&mut self) {
        if !self.enqueued && self.uploads.is_empty() {
            return;
        }
        if self.stream.synchronize().is_ok() {
            self.uploads.clear();
            self.enqueued = false;
        } else if !self.uploads.is_empty() {
            std::mem::forget(std::mem::take(&mut self.uploads));
        }
    }
}

pub struct Submission {
    device: Device,
    in_flight_uploads: InFlightUploads,
}

pub struct Execution {
    in_flight_uploads: InFlightUploads,
}

impl NativeSubmission<Hip> for Submission {
    type Handle = CompiledKernel;
    type Device = Device;
    type Execution = Execution;

    fn execute(
        &mut self,
        command: &ExecutableCommand<Hip>,
        env: &mut ExecutionEnvironment<'_, Hip, CompiledKernel, Device>,
    ) -> Result<(), ExecutionError> {
        match command {
            ExecutableCommand::Launch {
                kernel,
                descriptor,
                grid,
                workgroup,
                empty,
                bindings,
                nat_args,
                scalar_args,
                result_slots,
                locals,
                addressable_resources,
                local_totals,
                scratch,
                abi,
            } => self.launch(
                *kernel,
                *descriptor,
                grid,
                workgroup,
                empty,
                bindings,
                nat_args,
                scalar_args,
                result_slots,
                locals,
                addressable_resources,
                local_totals,
                *scratch,
                abi,
                env,
            ),
            ExecutableCommand::Copy {
                source,
                destination,
                bytes,
            } => self.copy(source, destination, evaluate(bytes, env.values()), env),
            ExecutableCommand::Fill {
                destination,
                value,
                bytes,
            } => self.fill(destination, *value, evaluate(bytes, env.values()), env),
            ExecutableCommand::ScalarMove { from, to } => {
                let value = env
                    .values()
                    .get(from.symbol())
                    .unwrap_or_else(|| panic!("prepared scalar move reads an unbound slot"));
                env.set_slot(*to, value);
                Ok(())
            }
            ExecutableCommand::ScalarRead {
                source,
                bounds: _,
                byte_offset,
                to,
            } => self.scalar_read(source, evaluate(byte_offset, env.values()), *to, env),
        }
    }

    fn complete_prefix(&mut self) -> Result<(), ExecutionError> {
        self.synchronize_pending()
    }

    fn submit(self) -> Self::Execution {
        Execution {
            in_flight_uploads: self.in_flight_uploads,
        }
    }
}

impl NativeExecution for Execution {
    fn complete(&mut self) -> Result<(), ExecutionError> {
        self.in_flight_uploads.complete()
    }
}

impl Submission {
    fn fill_piece(
        device: &Device,
        in_flight: &mut InFlightUploads,
        issue: &crate::enqueue::Enqueue,
        pointer: u64,
        value: FillValue,
        bytes: u64,
    ) -> Result<(), ExecutionError> {
        let count = usize::try_from(bytes / value.width())
            .unwrap_or_else(|_| panic!("prepared HIP fill exceeds usize"));
        let driver = &device.context.driver;
        unsafe {
            match value {
                FillValue::U8(pattern) => {
                    driver
                        .check(
                            issue.memset_d8_async(pointer, pattern[0], count, device.stream.raw()),
                            "device fill",
                        )
                        .map_err(submission_error)?;
                    in_flight.mark_enqueued();
                    Ok(())
                }
                FillValue::U16(pattern) => {
                    driver
                        .check(
                            issue.memset_d16_async(
                                pointer,
                                u16::from_le_bytes(pattern),
                                count,
                                device.stream.raw(),
                            ),
                            "device fill",
                        )
                        .map_err(submission_error)?;
                    in_flight.mark_enqueued();
                    Ok(())
                }
                FillValue::U32(pattern) => {
                    driver
                        .check(
                            issue.memset_d32_async(
                                pointer,
                                u32::from_le_bytes(pattern),
                                count,
                                device.stream.raw(),
                            ),
                            "device fill",
                        )
                        .map_err(submission_error)?;
                    in_flight.mark_enqueued();
                    Ok(())
                }
                FillValue::U64(pattern) => {
                    let low = u32::from_le_bytes([pattern[0], pattern[1], pattern[2], pattern[3]]);
                    let high = u32::from_le_bytes([pattern[4], pattern[5], pattern[6], pattern[7]]);
                    if low == high {
                        driver
                            .check(
                                issue.memset_d32_async(
                                    pointer,
                                    low,
                                    count * 2,
                                    device.stream.raw(),
                                ),
                                "device fill",
                            )
                            .map_err(submission_error)?;
                        in_flight.mark_enqueued();
                        Ok(())
                    } else {
                        for (offset, half) in [(0, low), (4, high)] {
                            driver
                                .check(
                                    issue.memset_d2d32_async(
                                        pointer + offset,
                                        8,
                                        half,
                                        1,
                                        count,
                                        device.stream.raw(),
                                    ),
                                    "device fill",
                                )
                                .map_err(submission_error)?;
                            in_flight.mark_enqueued();
                        }
                        Ok(())
                    }
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn launch(
        &mut self,
        kernel_id: ExecutableKernelId,
        mode: HipLaunchMode,
        grid_exprs: &[seismic_lang::expr::compiled::CompiledNat; 3],
        workgroup_exprs: &[seismic_lang::expr::compiled::CompiledNat; 3],
        empty: &seismic_lang::expr::compiled::CompiledPredicate,
        bindings: &[CompiledBufferView],
        nat_args: &[seismic_lang::expr::compiled::CompiledNat],
        scalar_args: &[seismic_lang::expr::SymbolId],
        result_slots: &[seismic_ir::schedule::AnyScalarSlot],
        locals: &[CompiledLocalLayout],
        addressable_resources: &[seismic_compiler::executable::CompiledAddressableResource],
        totals: &CompiledLocalClassTotals,
        scratch_bindings: seismic_compiler::executable::LaunchScratchBindings,
        abi: &KernelAbiBindings,
        env: &mut ExecutionEnvironment<'_, Hip, CompiledKernel, Device>,
    ) -> Result<(), ExecutionError> {
        if env.predicate(empty) {
            return Ok(());
        }
        let kernel = env.kernel_handle(kernel_id);
        let grid = grid_exprs
            .each_ref()
            .map(|value| evaluate(value, env.values()));
        let workgroup = workgroup_exprs
            .each_ref()
            .map(|value| evaluate(value, env.values()));
        if grid.contains(&0) || workgroup.contains(&0) {
            return Ok(());
        }
        let mut resolved_views = Vec::with_capacity(bindings.len());
        for binding in bindings {
            resolved_views.push(env.resolve_view(binding)?);
        }
        let buffer_words = resolved_views
            .iter()
            .map(|resolved| {
                resolved
                    .buffer
                    .pointer()
                    .checked_add(resolved.byte_offset)
                    .unwrap_or_else(|| panic!("prepared HIP buffer address overflows"))
            })
            .collect::<Vec<_>>();
        let values = env.values();
        let workgroup_bytes = evaluate(&totals.workgroup_bytes, values);
        let participant_bytes = evaluate(&totals.participant_bytes, values);
        let register_bytes = evaluate(&totals.register_bytes, values);
        let words = kernel
            .layout
            .words
            .populate(KernelWordValues {
                nat_args: nat_args.iter().map(|value| evaluate(value, values)),
                scalar_args: scalar_args.iter().copied().map(|symbol| {
                    values
                        .get(symbol)
                        .unwrap_or_else(|| panic!("prepared HIP scalar argument is unbound"))
                }),
                bindings: resolved_views
                    .iter()
                    .map(|view| (view.extents.as_slice(), view.strides.as_slice())),
                locals: locals.iter().map(|local| LocalWordValues {
                    byte_offset: evaluate(&local.byte_offset, values),
                    extents: local
                        .extents
                        .iter()
                        .map(move |value| evaluate(value, values)),
                    strides: local
                        .strides
                        .iter()
                        .map(move |value| evaluate(value, values)),
                }),
                addressable_resources: addressable_resources.iter().map(|resource| {
                    (
                        evaluate(&resource.offset_units, values),
                        evaluate(&resource.units, values),
                    )
                }),
                grid,
                workgroup,
                local_totals: [workgroup_bytes, participant_bytes, register_bytes],
            })
            .map_err(|error| {
                ExecutionError::ConstructionContradiction(format!(
                    "native scalar ABI quantity does not fit its planned word: {error:?}"
                ))
            })?;

        let buffers = abi_buffer(abi, KernelAbiAllocationRole::BufferTable, env);
        let word_table = abi_buffer(abi, KernelAbiAllocationRole::WordTable, env);
        let results = abi_buffer(abi, KernelAbiAllocationRole::ScalarResults, env);
        if scratch_bindings
            .allocation(seismic_ir::storage::LaunchLocalKind::Workgroup)
            .is_some()
        {
            panic!("HIP native-dynamic workgroup storage received an invocation scratch binding");
        }
        let participant = scratch_pointer(
            scratch_bindings.allocation(seismic_ir::storage::LaunchLocalKind::Participant),
            env,
        );
        let registers = scratch_pointer(
            scratch_bindings.allocation(seismic_ir::storage::LaunchLocalKind::Register),
            env,
        );
        let frame = LaunchFrame {
            buffers: abi_pointer(buffers),
            words: abi_pointer(word_table),
            results: abi_pointer(results),
            participant_scratch: participant,
            register_scratch: registers,
        };
        let frame_alloc = abi_buffer(abi, KernelAbiAllocationRole::LaunchFrame, env);
        let buffer_bytes = words_bytes(&buffer_words);
        let word_bytes = words_bytes(&words);
        let frame_bytes = unsafe {
            std::slice::from_raw_parts(
                (&frame as *const LaunchFrame).cast::<u8>(),
                std::mem::size_of::<LaunchFrame>(),
            )
        };
        self.enqueue_uploads(&[
            (buffers, buffer_bytes.as_slice()),
            (word_table, word_bytes.as_slice()),
            (frame_alloc, frame_bytes),
        ])?;
        launch(
            &self.device,
            kernel,
            mode,
            abi_pointer(frame_alloc),
            grid,
            workgroup,
            workgroup_bytes,
        )?;
        self.in_flight_uploads.mark_enqueued();
        if !result_slots.is_empty() {
            self.synchronize_pending()?;
            let mut result_words = vec![0u8; result_slots.len() * 8];
            results
                .buffer
                .download_at(abi_offset(results), &mut result_words)
                .map_err(synchronization_error)?;
            for (index, slot) in result_slots.iter().enumerate() {
                let raw = u64::from_le_bytes(
                    result_words[index * 8..index * 8 + 8]
                        .try_into()
                        .expect("fixed result word"),
                );
                env.set_slot(*slot, slot.kind().decode_word(raw));
            }
        }
        Ok(())
    }

    fn enqueue_uploads(
        &mut self,
        uploads: &[(&RuntimeBuffer<Buffer>, &[u8])],
    ) -> Result<(), ExecutionError> {
        let total = uploads
            .iter()
            .try_fold(0usize, |total, (_, bytes)| total.checked_add(bytes.len()))
            .unwrap_or_else(|| panic!("closed HIP ABI upload batch exceeds host address space"));
        if total == 0 {
            return Ok(());
        }
        let mut staging =
            PinnedUpload::new(&self.device.context, &self.device.stores.host.own(), total)?;
        let mut segments = Vec::with_capacity(uploads.len());
        let mut source_offset = 0usize;
        for (buffer, bytes) in uploads {
            if u64::try_from(bytes.len()).unwrap_or(u64::MAX) > buffer.accessible_bytes {
                panic!("closed HIP ABI allocation is smaller than its canonical upload")
            }
            let end = source_offset + bytes.len();
            staging.bytes_mut()[source_offset..end].copy_from_slice(bytes);
            segments.push((source_offset, abi_pointer(buffer), bytes.len()));
            source_offset = end;
        }
        for (source_offset, destination, bytes) in segments {
            if let Err(error) =
                staging.upload(&self.device.stream, source_offset, destination, bytes)
            {
                self.in_flight_uploads.push(staging);
                return Err(submission_error(error));
            }
        }
        self.in_flight_uploads.push(staging);
        Ok(())
    }

    fn synchronize_pending(&mut self) -> Result<(), ExecutionError> {
        self.in_flight_uploads.complete()
    }

    fn copy(
        &mut self,
        source: &CompiledBufferView,
        destination: &CompiledBufferView,
        bytes: u64,
        env: &ExecutionEnvironment<'_, Hip, CompiledKernel, Device>,
    ) -> Result<(), ExecutionError> {
        let source = env.resolve_view(source)?;
        let destination = env.resolve_view(destination)?;
        let _current = self
            .device
            .context
            .enter()
            .map_err(|e| self.device.classify_submission(e))?;
        let issue = self.device.context.enqueue();
        let count =
            usize::try_from(bytes).unwrap_or_else(|_| panic!("prepared HIP copy exceeds usize"));
        unsafe {
            self.device
                .context
                .driver
                .check(
                    issue.memcpy_device_async(
                        destination.buffer.pointer() + destination.byte_offset,
                        source.buffer.pointer() + source.byte_offset,
                        count,
                        self.device.stream.raw(),
                    ),
                    "device copy",
                )
                .map_err(|e| self.device.classify_submission(e))?;
        }
        self.in_flight_uploads.mark_enqueued();
        Ok(())
    }

    fn fill(
        &mut self,
        destination: &CompiledBufferView,
        value: FillValue,
        bytes: u64,
        env: &ExecutionEnvironment<'_, Hip, CompiledKernel, Device>,
    ) -> Result<(), ExecutionError> {
        let destination = env.resolve_view(destination)?;
        if bytes % value.width() != 0 || destination.byte_offset % value.width() != 0 {
            panic!("prepared HIP fill is not element aligned")
        }
        let _current = self.device.context.enter().map_err(submission_error)?;
        let issue = self.device.context.enqueue();
        Self::fill_piece(
            &self.device,
            &mut self.in_flight_uploads,
            issue,
            destination.buffer.pointer() + destination.byte_offset,
            value,
            bytes,
        )
    }

    fn scalar_read(
        &mut self,
        source: &CompiledBufferView,
        offset: u64,
        to: AnyScalarSlot,
        env: &mut ExecutionEnvironment<'_, Hip, CompiledKernel, Device>,
    ) -> Result<(), ExecutionError> {
        self.synchronize_pending()?;
        let source = env.resolve_view(source)?;
        let mut bytes = [0u8; 8];
        let width = to.kind().bytes() as usize;
        let absolute = source
            .byte_offset
            .checked_add(offset)
            .unwrap_or_else(|| panic!("prepared HIP scalar-read offset overflows"));
        source
            .buffer
            .download_at(
                usize::try_from(absolute)
                    .unwrap_or_else(|_| panic!("prepared HIP scalar-read offset exceeds usize")),
                &mut bytes[..width],
            )
            .map_err(synchronization_error)?;
        env.set_slot(to, to.kind().decode_word(u64::from_le_bytes(bytes)));
        Ok(())
    }
}

fn launch(
    device: &Device,
    kernel: &CompiledKernel,
    mode: HipLaunchMode,
    frame: u64,
    grid: [u64; 3],
    block: [u64; 3],
    shared: u64,
) -> Result<(), ExecutionError> {
    let module = kernel.module();
    if module.context().ordinal() != device.context.ordinal() {
        panic!("compiled HIP kernel and execution device use different primary contexts")
    }
    let grid = grid.map(|v| {
        u32::try_from(v).unwrap_or_else(|_| panic!("prepared HIP grid exceeds driver ABI"))
    });
    let block = block.map(|v| {
        u32::try_from(v).unwrap_or_else(|_| panic!("prepared HIP workgroup exceeds driver ABI"))
    });
    let shared = u32::try_from(shared)
        .unwrap_or_else(|_| panic!("prepared HIP workgroup storage exceeds driver ABI"));
    let mut frame = frame;
    let mut params = [(&mut frame as *mut u64).cast::<c_void>()];
    let context = module.context();
    let _current = context.enter().map_err(submission_error)?;
    let status = unsafe {
        context.enqueue().launch(
            mode == HipLaunchMode::CooperativeGrid,
            module.function(kernel.function),
            grid,
            block,
            shared,
            device.stream.raw(),
            params.as_mut_ptr(),
            std::ptr::null_mut(),
        )
    };
    context
        .driver
        .check(status, "kernel launch")
        .map_err(submission_error)
}

fn scratch_pointer(
    allocation: Option<ExecutableAllocationId>,
    env: &ExecutionEnvironment<'_, Hip, CompiledKernel, Device>,
) -> u64 {
    let Some(allocation) = allocation else {
        return 0;
    };
    let runtime = env.buffer(allocation);
    runtime
        .buffer
        .pointer()
        .checked_add(runtime.base_offset)
        .unwrap_or_else(|| panic!("core scratch binding address overflows"))
}

fn abi_buffer<'a>(
    bindings: &KernelAbiBindings,
    role: KernelAbiAllocationRole,
    env: &'a ExecutionEnvironment<'_, Hip, CompiledKernel, Device>,
) -> &'a RuntimeBuffer<Buffer> {
    env.buffer(bindings.allocation(role))
}

fn abi_offset(buffer: &RuntimeBuffer<Buffer>) -> usize {
    usize::try_from(buffer.base_offset)
        .unwrap_or_else(|_| panic!("prepared HIP ABI offset exceeds usize"))
}

fn abi_pointer(buffer: &RuntimeBuffer<Buffer>) -> u64 {
    buffer
        .buffer
        .pointer()
        .checked_add(buffer.base_offset)
        .unwrap_or_else(|| panic!("prepared HIP ABI address overflows"))
}

fn words_bytes(values: &[u64]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn evaluate(value: &seismic_lang::expr::compiled::CompiledNat, values: &InvocationValues) -> u64 {
    value
        .evaluate_u64(values)
        .unwrap_or_else(|error| panic!("prepared HIP expression failed evaluation: {error:?}"))
}

/// `hipErrorOutOfMemory`.
pub(crate) const OUT_OF_MEMORY: i32 = 2;

pub(crate) fn allocation_error(
    bytes: u64,
    reading: impl FnOnce() -> RefusalReading,
) -> impl FnOnce(DriverError) -> ExecutionError {
    move |error| {
        if error.is_device_loss() {
            ExecutionError::DeviceLost(error.to_string())
        } else if error.code == OUT_OF_MEMORY {
            ExecutionError::DeviceRefused {
                required: bytes,
                reading: reading(),
            }
        } else {
            ExecutionError::AllocationFailed(error.to_string())
        }
    }
}

fn counted_driver_memory(
    descriptor: &crate::profile::DeviceDescriptor,
) -> Result<Option<Arc<seismic_native_target::process::DriverMemory>>, ExecutionError> {
    if !descriptor.memory_is_host() {
        return Ok(None);
    }
    let pci = descriptor.pci;
    match seismic_native_target::process::count_driver_memory(
        u128::from_le_bytes(descriptor.uuid),
        || crate::rocm_smi::context_bytes(pci),
    ) {
        Ok(memory) => Ok(Some(memory)),
        Err(_) => Ok(None),
    }
}

fn opening_error(error: DriverError) -> TargetError {
    let busy = error.is_busy();
    let reason = if error.is_device_loss() {
        ExecutionError::DeviceLost(error.to_string())
    } else {
        ExecutionError::SubmissionFailed(error.to_string())
    }
    .to_string();
    match busy {
        true => TargetError::DeviceBusy(reason),
        false => TargetError::DeviceUnavailable(reason),
    }
}

pub fn wddm_non_local_room(
    budget: u64,
    current_usage: u64,
    tracked_registered: u64,
) -> Option<(u64, u64)> {
    seismic_topology::wddm_non_local_room(budget, current_usage, tracked_registered)
}

pub fn wddm_non_local_headroom(
    budget: u64,
    current_usage: u64,
    tracked_registered: u64,
) -> Option<u64> {
    seismic_topology::wddm_non_local_headroom(budget, current_usage, tracked_registered)
}

pub(crate) fn classify_driver_error(
    error: DriverError,
    required: u64,
    reading: impl FnOnce() -> RefusalReading,
) -> ExecutionError {
    if error.is_device_loss() {
        ExecutionError::DeviceLost(error.to_string())
    } else if error.code == OUT_OF_MEMORY {
        ExecutionError::DeviceRefused {
            required,
            reading: reading(),
        }
    } else {
        ExecutionError::SubmissionFailed(error.to_string())
    }
}

fn transfer_error(
    error: DriverError,
    bytes: u64,
    reading: impl FnOnce() -> RefusalReading,
) -> ExecutionError {
    classify_driver_error(error, bytes.max(1), reading)
}

pub(crate) fn submission_error(error: DriverError) -> ExecutionError {
    classify_driver_error(error, 0, || RefusalReading::Unread)
}

fn synchronization_error(error: DriverError) -> ExecutionError {
    if error.is_device_loss() {
        ExecutionError::DeviceLost(error.to_string())
    } else {
        ExecutionError::SynchronizationFailed(error.to_string())
    }
}
