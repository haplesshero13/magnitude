//! Asynchronous copy engine queue on a dedicated HIP stream alongside
//! compute, using `hipMemcpy{HtoD,DtoH,DtoD}Async` and `hipStreamWriteValue32`.

use crate::buffer::Buffer;
use crate::direct::HostWord;
use crate::driver::Stream;
use crate::executor::{Device, PooledEvent};
use seismic_compiler::errors::ExecutionError;
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

pub struct TransferRun<'a> {
    pub source: &'a Buffer,
    pub source_offset: u64,
    pub destination: &'a Buffer,
    pub destination_offset: u64,
    pub bytes: u64,
}

pub enum TransferItem<'a> {
    Run(TransferRun<'a>),
    Signal {
        word: &'a Buffer,
        offset: u64,
        value: u32,
    },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CopyError {
    RefusedBeforeIssue(ExecutionError),
    PossiblyIssued(ExecutionError),
}

impl CopyError {
    pub fn into_execution(self) -> ExecutionError {
        match self {
            Self::RefusedBeforeIssue(error) | Self::PossiblyIssued(error) => error,
        }
    }
}

const MISSING_STREAM_VALUES: &str =
    "the HIP runtime lacks hipStreamWriteValue32/hipStreamWaitValue32 stream memory operations";

enum WaitDone {
    Batch(u32),
    Event(PooledEvent),
}

struct PendingWait {
    done: WaitDone,
    _events: Vec<Arc<PooledEvent>>,
}

struct QueueState {
    fault: Option<String>,
    queued: u32,
    pending_waits: VecDeque<PendingWait>,
}

pub struct TransferQueue {
    device: Device,
    stream: Arc<Stream>,
    done: std::mem::ManuallyDrop<HostWord>,
    faulted: AtomicBool,
    state: std::sync::Mutex<QueueState>,
}

unsafe impl Send for TransferQueue {}
unsafe impl Sync for TransferQueue {}

fn submission(error: crate::driver::DriverError) -> ExecutionError {
    crate::executor::submission_error(error)
}

enum Checked {
    Upload {
        source: *const u8,
        destination: u64,
        bytes: usize,
    },
    Download {
        source: u64,
        destination: *mut u8,
        bytes: usize,
    },
    Within {
        source: u64,
        destination: u64,
        bytes: usize,
    },
    Signal {
        word: u64,
        value: u32,
    },
}

impl TransferQueue {
    pub fn new(device: &Device) -> Result<Self, ExecutionError> {
        Self::with_stream(device, Stream::new(device.context()).map_err(submission)?)
    }

    pub fn new_high_priority(device: &Device) -> Result<Self, ExecutionError> {
        Self::with_stream(
            device,
            Stream::new_high_priority(device.context()).map_err(submission)?,
        )
    }

    fn with_stream(device: &Device, stream: Arc<Stream>) -> Result<Self, ExecutionError> {
        if !device.context().driver.enqueue.stream_values() {
            return Err(ExecutionError::SubmissionFailed(
                MISSING_STREAM_VALUES.into(),
            ));
        }
        Ok(Self {
            device: device.clone(),
            stream,
            done: std::mem::ManuallyDrop::new(HostWord::new(device)?),
            faulted: AtomicBool::new(false),
            state: std::sync::Mutex::new(QueueState {
                fault: None,
                queued: 0,
                pending_waits: VecDeque::new(),
            }),
        })
    }

    pub fn copy(&self, items: &[TransferItem<'_>], value: u32) -> Result<(), CopyError> {
        self.copy_after_events(items, value, &[], false).map(|_| ())
    }

    pub fn copy_event(
        &self,
        items: &[TransferItem<'_>],
        value: u32,
    ) -> Result<Arc<PooledEvent>, CopyError> {
        self.copy_after_events(items, value, &[], true)
            .map(|event| event.expect("copy_after_events with record_event=true returns an event"))
    }

    fn take_completed_waits(&self, state: &mut QueueState) -> Vec<PendingWait> {
        let mut drained = Vec::new();
        let done_word = self.done.load();
        while let Some(front) = state.pending_waits.front() {
            let complete = match &front.done {
                WaitDone::Batch(value) => (done_word.wrapping_sub(*value) as i32) >= 0,
                WaitDone::Event(ev) => ev.query().unwrap_or(false),
            };
            if complete {
                if let Some(item) = state.pending_waits.pop_front() {
                    drained.push(item);
                }
            } else {
                break;
            }
        }
        drained
    }

    pub fn copy_after_events(
        &self,
        items: &[TransferItem<'_>],
        value: u32,
        wait_events: &[Arc<PooledEvent>],
        record_event: bool,
    ) -> Result<Option<Arc<PooledEvent>>, CopyError> {
        let checked = items
            .iter()
            .map(Self::check)
            .collect::<Result<Vec<_>, _>>()
            .map_err(CopyError::RefusedBeforeIssue)?;
        let event = if record_event {
            Some(Arc::new(
                self.device
                    .event_pool()
                    .acquire_stream_sync(self.device.context())
                    .map_err(submission)
                    .map_err(CopyError::RefusedBeforeIssue)?,
            ))
        } else {
            None
        };
        let mut faulted_now = false;
        let mut failure = None;
        let drained_waits = {
            let mut state = self
                .state
                .lock()
                .expect("transfer queue lock is never poisoned");
            let drained = self.take_completed_waits(&mut state);
            if let Some(reason) = state.fault.clone() {
                drop(state);
                drop(drained);
                return Err(CopyError::RefusedBeforeIssue(
                    ExecutionError::SubmissionFailed(format!("the transfer queue faulted: {reason}")),
                ));
            }
            let mut enqueued_waits = Vec::with_capacity(wait_events.len());
            let wait_result = if wait_events.is_empty() {
                Ok(())
            } else {
                let context = self.device.context();
                context.enter().and_then(|_current| {
                    for ev in wait_events {
                        let status = unsafe {
                            context
                                .enqueue()
                                .stream_wait_event(self.stream.raw(), ev.raw())
                        };
                        context
                            .driver
                            .check(status, "hipStreamWaitEvent (transfer wait)")?;
                        enqueued_waits.push(Arc::clone(ev));
                    }
                    Ok(())
                })
            };
            let queued = wait_result
                .and_then(|()| self.queue(&checked, value))
                .and_then(|()| {
                    if let Some(ev) = &event {
                        ev.record(&self.stream)?;
                    }
                    Ok(())
                })
                .map_err(|e| self.device.classify_submission(e))
                .and_then(|()| {
                    self.stream
                        .flush_submission()
                        .map_err(|e| self.device.classify_submission(e))
                });
            if !enqueued_waits.is_empty() {
                state.pending_waits.push_back(PendingWait {
                    done: WaitDone::Batch(value),
                    _events: enqueued_waits,
                });
            }
            match queued {
                Ok(()) => {
                    state.queued = value;
                }
                Err(error) => {
                    state.fault = Some(error.to_string());
                    self.faulted.store(true, Ordering::Release);
                    faulted_now = true;
                    failure = Some(error);
                }
            }
            drained
        };
        drop(drained_waits);
        if faulted_now {
            self.done.wake();
        }
        if let Some(error) = failure {
            return Err(CopyError::PossiblyIssued(error));
        }
        Ok(event)
    }

    pub fn wait(&self, value: u32, timeout: std::time::Duration) -> Result<bool, ExecutionError> {
        let reached = |done: u32| (done.wrapping_sub(value) as i32) >= 0;
        if reached(self.done.load()) || self.faulted() {
            return self.completed(value);
        }
        let deadline = std::time::Instant::now() + timeout;
        let mut spins = 0u32;
        loop {
            if reached(self.done.load()) || self.faulted() {
                return self.completed(value);
            }
            let Some(remaining) = deadline.checked_duration_since(std::time::Instant::now()) else {
                return self.completed(value);
            };
            if spins < 64 {
                std::hint::spin_loop();
                spins += 1;
            } else if spins < 128 {
                std::thread::yield_now();
                spins += 1;
            } else {
                std::thread::sleep(remaining.min(std::time::Duration::from_micros(200)));
            }
        }
    }

    pub fn synchronize(&self) -> Result<(), ExecutionError> {
        if self.faulted() {
            let state = self
                .state
                .lock()
                .expect("transfer queue lock is never poisoned");
            if let Some(reason) = state.fault.as_deref() {
                return Err(ExecutionError::SubmissionFailed(format!(
                    "the transfer queue faulted: {reason}"
                )));
            }
        }
        self.stream.synchronize_direct().map_err(submission)
    }

    pub fn with_direct_batch_signaled<R>(
        &self,
        value: u32,
        wait_events: &[Arc<PooledEvent>],
        record_event: bool,
        f: impl FnOnce(&mut crate::direct::DirectBatch) -> Result<R, ExecutionError>,
    ) -> Result<(R, Option<Arc<PooledEvent>>), CopyError> {
        let event = if record_event {
            Some(Arc::new(
                self.device
                    .event_pool()
                    .acquire_stream_sync(self.device.context())
                    .map_err(submission)
                    .map_err(CopyError::RefusedBeforeIssue)?,
            ))
        } else {
            None
        };
        let mut faulted_now = false;
        let (out, drained_waits) = {
            let mut state = self
                .state
                .lock()
                .expect("transfer queue lock is never poisoned");
            let drained = self.take_completed_waits(&mut state);
            if let Some(reason) = state.fault.clone() {
                drop(state);
                drop(drained);
                return Err(CopyError::RefusedBeforeIssue(
                    ExecutionError::SubmissionFailed(format!("the transfer queue faulted: {reason}")),
                ));
            }
            let mut enqueued_waits = Vec::with_capacity(wait_events.len());
            let wait_res = if wait_events.is_empty() {
                Ok(())
            } else {
                let context = self.device.context();
                context.enter().and_then(|_current| {
                    for ev in wait_events {
                        let status = unsafe {
                            context
                                .enqueue()
                                .stream_wait_event(self.stream.raw(), ev.raw())
                        };
                        context
                            .driver
                            .check(status, "hipStreamWaitEvent (transfer kernel wait)")?;
                        enqueued_waits.push(Arc::clone(ev));
                    }
                    Ok(())
                })
            };
            if !enqueued_waits.is_empty() {
                state.pending_waits.push_back(PendingWait {
                    done: WaitDone::Batch(value),
                    _events: enqueued_waits,
                });
            }
            let out = if let Err(err) = wait_res {
                let err = submission(err);
                state.fault = Some(err.to_string());
                self.faulted.store(true, Ordering::Release);
                faulted_now = true;
                Err(CopyError::PossiblyIssued(err))
            } else {
                let mut batch =
                    crate::direct::DirectBatch::on_stream(&self.device, self.stream.clone());
                let res = f(&mut batch);
                match res {
                    Ok(out) => {
                        batch.disarm();
                        let signaled = self
                            .queue(&[], value)
                            .and_then(|()| {
                                if let Some(ev) = &event {
                                    ev.record(&self.stream)?;
                                }
                                Ok(())
                            })
                            .and_then(|()| self.stream.flush_submission())
                            .map_err(|e| self.device.classify_submission(e));
                        match signaled {
                            Ok(()) => {
                                state.queued = value;
                                Ok((out, event))
                            }
                            Err(err) => {
                                state.fault = Some(err.to_string());
                                self.faulted.store(true, Ordering::Release);
                                faulted_now = true;
                                Err(CopyError::PossiblyIssued(err))
                            }
                        }
                    }
                    Err(err) => {
                        let _ = batch.abandon();
                        state.fault = Some(err.to_string());
                        self.faulted.store(true, Ordering::Release);
                        faulted_now = true;
                        Err(CopyError::PossiblyIssued(err))
                    }
                }
            };
            (out, drained)
        };
        drop(drained_waits);
        if faulted_now {
            self.done.wake();
        }
        out
    }

    pub fn write_word(&self, device_address: u64, value: u32) -> Result<(), ExecutionError> {
        self.write_word_after_events(device_address, value, &[])
    }

    pub fn write_word_after_events(
        &self,
        device_address: u64,
        value: u32,
        wait_events: &[Arc<PooledEvent>],
    ) -> Result<(), ExecutionError> {
        let done_event = if wait_events.is_empty() {
            None
        } else {
            Some(
                self.device
                    .event_pool()
                    .acquire_stream_sync(self.device.context())
                    .map_err(submission)?,
            )
        };
        let mut faulted_now = false;
        let mut failure = None;
        let drained_waits = {
            let mut state = self
                .state
                .lock()
                .expect("transfer queue lock is never poisoned");
            let drained = self.take_completed_waits(&mut state);
            if let Some(reason) = state.fault.clone() {
                drop(state);
                drop(drained);
                return Err(ExecutionError::SubmissionFailed(format!(
                    "the transfer queue faulted: {reason}"
                )));
            }
            let mut enqueued_waits = Vec::with_capacity(wait_events.len());
            let context = self.device.context();
            let result = context
                .enter()
                .and_then(|_current| {
                    let issue = context.enqueue();
                    for ev in wait_events {
                        let status = unsafe { issue.stream_wait_event(self.stream.raw(), ev.raw()) };
                        context
                            .driver
                            .check(status, "hipStreamWaitEvent (transfer signal gate wait)")?;
                        enqueued_waits.push(Arc::clone(ev));
                    }
                    let status =
                        unsafe { issue.write_value_32(self.stream.raw(), device_address, value, 0) }
                            .ok_or_else(|| crate::driver::DriverError {
                                operation: "transfer signal gate",
                                code: 0,
                                description: MISSING_STREAM_VALUES.into(),
                            })?;
                    context.driver.check(status, "transfer signal gate")?;
                    if let Some(ref ev) = done_event {
                        ev.record(&self.stream)?;
                    }
                    Ok(())
                })
                .and_then(|()| self.stream.flush_submission())
                .map_err(|e| self.device.classify_submission(e));
            if !enqueued_waits.is_empty() {
                if let Some(ev) = done_event {
                    state.pending_waits.push_back(PendingWait {
                        done: WaitDone::Event(ev),
                        _events: enqueued_waits,
                    });
                }
            }
            if let Err(error) = result {
                state.fault = Some(error.to_string());
                self.faulted.store(true, Ordering::Release);
                faulted_now = true;
                failure = Some(error);
            }
            drained
        };
        drop(drained_waits);
        if faulted_now {
            self.done.wake();
        }
        if let Some(error) = failure {
            return Err(error);
        }
        Ok(())
    }

    fn faulted(&self) -> bool {
        self.faulted.load(Ordering::Acquire)
    }

    fn check(item: &TransferItem<'_>) -> Result<Checked, ExecutionError> {
        let refused = |why: &str| ExecutionError::SubmissionFailed(why.into());
        let run = match item {
            TransferItem::Run(run) => run,
            TransferItem::Signal {
                word,
                offset,
                value,
            } => {
                if offset % 4 != 0 || offset.checked_add(4).is_none_or(|end| end > word.len()) {
                    return Err(refused(
                        "a transfer signal's word lies outside its buffer or is unaligned",
                    ));
                }
                return Ok(Checked::Signal {
                    word: word.pointer() + offset,
                    value: *value,
                });
            }
        };
        let within = |buffer: &Buffer, offset: u64| {
            offset
                .checked_add(run.bytes)
                .is_some_and(|end| end <= buffer.len())
        };
        if !within(run.source, run.source_offset)
            || !within(run.destination, run.destination_offset)
        {
            return Err(refused("a transfer run lies outside its buffers"));
        }
        let host = |bytes: u64| {
            usize::try_from(bytes).map_err(|_| refused("a transfer run exceeds the host"))
        };
        let (source_host, destination_host) =
            (run.source.host_address(), run.destination.host_address());
        if source_host.is_some() && destination_host.is_some() {
            return Err(refused(
                "a transfer run between host memory: the host copies it",
            ));
        }
        let bytes = host(run.bytes)?;
        let (source, destination) = (
            run.source.pointer() + run.source_offset,
            run.destination.pointer() + run.destination_offset,
        );
        Ok(match (source_host, destination_host) {
            (Some(mapped), _) => Checked::Upload {
                source: unsafe { mapped.as_ptr().add(host(run.source_offset)?) },
                destination,
                bytes,
            },
            (None, Some(mapped)) => Checked::Download {
                source,
                destination: unsafe { mapped.as_ptr().add(host(run.destination_offset)?) },
                bytes,
            },
            (None, None) => Checked::Within {
                source,
                destination,
                bytes,
            },
        })
    }

    fn queue(&self, steps: &[Checked], value: u32) -> Result<(), crate::driver::DriverError> {
        let context = self.device.context();
        let _current = context.enter()?;
        let issue = context.enqueue();
        let driver = &context.driver;
        let stream = self.stream.raw();
        let write = |stream, word, value| {
            unsafe { issue.write_value_32(stream, word, value, 0) }.ok_or_else(|| {
                crate::driver::DriverError {
                    operation: "transfer signal",
                    code: 0,
                    description: MISSING_STREAM_VALUES.into(),
                }
            })
        };
        for step in steps {
            let status = match *step {
                Checked::Upload { bytes: 0, .. }
                | Checked::Download { bytes: 0, .. }
                | Checked::Within { bytes: 0, .. } => continue,
                Checked::Upload {
                    source,
                    destination,
                    bytes,
                } => unsafe { issue.upload_async(destination, source.cast(), bytes, stream) },
                Checked::Download {
                    source,
                    destination,
                    bytes,
                } => unsafe { issue.download_async(destination.cast(), source, bytes, stream) },
                Checked::Within {
                    source,
                    destination,
                    bytes,
                } => unsafe { issue.memcpy_device_async(destination, source, bytes, stream) },
                Checked::Signal { word, value } => write(stream, word, value)?,
            };
            driver.check(status, "transfer copy")?;
        }
        let status = write(stream, self.done.device_address(), value)?;
        driver.check(status, "transfer completion")
    }

    pub fn completed(&self, value: u32) -> Result<bool, ExecutionError> {
        let reached = || (self.done.load().wrapping_sub(value) as i32) >= 0;
        if !self.faulted() && reached() {
            return Ok(true);
        }
        if !self.stream.query().map_err(submission)? {
            return Ok(false);
        }
        if !self.faulted() && reached() {
            return Ok(true);
        }
        let fault = self
            .state
            .lock()
            .expect("transfer queue lock is never poisoned")
            .fault
            .clone();
        match fault {
            Some(fault) => Err(ExecutionError::SubmissionFailed(format!(
                "the transfer queue faulted: {fault}"
            ))),
            None => Ok(reached()),
        }
    }
}

impl Drop for TransferQueue {
    fn drop(&mut self) {
        if self.stream.synchronize().is_ok() {
            unsafe { std::mem::ManuallyDrop::drop(&mut self.done) };
        } else if let Ok(mut state) = self.state.lock() {
            std::mem::forget(std::mem::take(&mut state.pending_waits));
        }
    }
}
