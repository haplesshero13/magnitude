//! The one way device work is enqueued: the HIP runtime's enqueue calls are
//! private to [`Enqueue`], so every enqueue site goes through its methods
//! (reached as `Context::enqueue`). Each method is the HIP call (`unsafe` as it
//! is), returning its `hipError_t` result code; an optional call returns `None`
//! where the loaded library lacks it.

use libloading::Library;
use std::ffi::{c_int, c_uchar, c_uint, c_void};

type Handle = *mut c_void;
type ResultCode = c_int;
type Launch = unsafe extern "C" fn(
    Handle,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    Handle,
    *mut *mut c_void,
    *mut *mut c_void,
) -> ResultCode;
/// `hipModuleLaunchCooperativeKernel` takes 10 arguments (no `extra` pointer).
type LaunchCooperative = unsafe extern "C" fn(
    Handle,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    c_uint,
    Handle,
    *mut *mut c_void,
) -> ResultCode;
/// `hipStreamWaitValue32(stream, ptr, value, flags, mask)` (5 arguments).
type StreamWaitValue32 = unsafe extern "C" fn(Handle, *mut c_void, u32, c_uint, u32) -> ResultCode;
/// `hipStreamWriteValue32(stream, ptr, value, flags)` (4 arguments).
type StreamWriteValue32 = unsafe extern "C" fn(Handle, *mut c_void, u32, c_uint) -> ResultCode;
/// `hipStreamWaitValue64(stream, ptr, value, flags, mask)` (5 arguments).
type StreamWaitValue64 = unsafe extern "C" fn(Handle, *mut c_void, u64, c_uint, u64) -> ResultCode;
/// `hipStreamWriteValue64(stream, ptr, value, flags)` (4 arguments).
type StreamWriteValue64 = unsafe extern "C" fn(Handle, *mut c_void, u64, c_uint) -> ResultCode;

/// The HIP runtime's enqueue calls, private to this module.
pub(crate) struct Enqueue {
    launch: Launch,
    launch_cooperative: Option<LaunchCooperative>,
    upload_async: unsafe extern "C" fn(*mut c_void, *const c_void, usize, Handle) -> ResultCode,
    download_async: unsafe extern "C" fn(*mut c_void, *mut c_void, usize, Handle) -> ResultCode,
    memcpy_device_async: unsafe extern "C" fn(*mut c_void, *mut c_void, usize, Handle) -> ResultCode,
    memcpy_peer_async:
        unsafe extern "C" fn(*mut c_void, c_int, *const c_void, c_int, usize, Handle) -> ResultCode,
    memset_d8_async: unsafe extern "C" fn(*mut c_void, c_uchar, usize, Handle) -> ResultCode,
    memset_d16_async: unsafe extern "C" fn(*mut c_void, u16, usize, Handle) -> ResultCode,
    memset_d32_async: unsafe extern "C" fn(*mut c_void, c_int, usize, Handle) -> ResultCode,
    memset_d2d32_async: Option<
        unsafe extern "C" fn(*mut c_void, usize, c_uint, usize, usize, Handle) -> ResultCode,
    >,
    event_record: unsafe extern "C" fn(Handle, Handle) -> ResultCode,
    stream_wait_event: unsafe extern "C" fn(Handle, Handle, c_uint) -> ResultCode,
    // HIP 4.4+: stream memory operations on 32-bit and 64-bit words.
    stream_wait_value_32: Option<StreamWaitValue32>,
    stream_write_value_32: Option<StreamWriteValue32>,
    stream_wait_value_64: Option<StreamWaitValue64>,
    stream_write_value_64: Option<StreamWriteValue64>,
    // HIP 4.3+: explicitly built kernel graphs.
    graph_launch: Option<unsafe extern "C" fn(Handle, Handle) -> ResultCode>,
}

impl Enqueue {
    /// The enqueue calls of `library` (`libamdhip64.so`), its optional ones
    /// where it has them.
    pub(crate) fn load(library: &Library) -> Result<Self, String> {
        unsafe fn required<T: Copy>(library: &Library, symbol: &str) -> Result<T, String> {
            unsafe {
                library
                    .get::<T>(format!("{symbol}\0").as_bytes())
                    .map(|symbol| *symbol)
                    .map_err(|error| format!("HIP driver symbol {symbol}: {error}"))
            }
        }
        unsafe fn optional<T: Copy>(library: &Library, symbol: &str) -> Option<T> {
            unsafe {
                library
                    .get::<T>(format!("{symbol}\0").as_bytes())
                    .ok()
                    .map(|symbol| *symbol)
            }
        }
        unsafe {
            Ok(Self {
                launch: required(library, "hipModuleLaunchKernel")?,
                launch_cooperative: optional(library, "hipModuleLaunchCooperativeKernel"),
                upload_async: required(library, "hipMemcpyHtoDAsync")?,
                download_async: required(library, "hipMemcpyDtoHAsync")?,
                memcpy_device_async: required(library, "hipMemcpyDtoDAsync")?,
                memcpy_peer_async: required(library, "hipMemcpyPeerAsync")?,
                memset_d8_async: required(library, "hipMemsetD8Async")?,
                memset_d16_async: required(library, "hipMemsetD16Async")?,
                memset_d32_async: required(library, "hipMemsetD32Async")?,
                memset_d2d32_async: optional(library, "hipMemsetD2D32Async"),
                event_record: required(library, "hipEventRecord")?,
                stream_wait_event: required(library, "hipStreamWaitEvent")?,
                stream_wait_value_32: optional(library, "hipStreamWaitValue32"),
                stream_write_value_32: optional(library, "hipStreamWriteValue32"),
                stream_wait_value_64: optional(library, "hipStreamWaitValue64"),
                stream_write_value_64: optional(library, "hipStreamWriteValue64"),
                graph_launch: optional(library, "hipGraphLaunch"),
            })
        }
    }

    /// Whether the HIP runtime exposes 32-bit stream memory operations.
    pub(crate) fn stream_values(&self) -> bool {
        self.stream_wait_value_32.is_some() && self.stream_write_value_32.is_some()
    }

    /// Whether the HIP runtime exposes 64-bit stream memory operations.
    #[allow(dead_code)]
    pub(crate) fn stream_values_64(&self) -> bool {
        self.stream_wait_value_64.is_some() && self.stream_write_value_64.is_some()
    }

    /// Whether the HIP runtime exposes `hipGraphLaunch`.
    pub(crate) fn has_graph_launch(&self) -> bool {
        self.graph_launch.is_some()
    }

    /// `hipModuleLaunchKernel`, or `hipModuleLaunchCooperativeKernel` where `cooperative`.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        &self,
        cooperative: bool,
        function: Handle,
        grid: [c_uint; 3],
        block: [c_uint; 3],
        shared: c_uint,
        stream: Handle,
        parameters: *mut *mut c_void,
        extra: *mut *mut c_void,
    ) -> ResultCode {
        if cooperative {
            if let Some(launch_coop) = self.launch_cooperative {
                return unsafe {
                    launch_coop(
                        function, grid[0], grid[1], grid[2], block[0], block[1], block[2], shared,
                        stream, parameters,
                    )
                };
            }
        }
        unsafe {
            (self.launch)(
                function, grid[0], grid[1], grid[2], block[0], block[1], block[2], shared, stream,
                parameters, extra,
            )
        }
    }

    pub unsafe fn upload_async(
        &self,
        destination: u64,
        source: *const c_void,
        bytes: usize,
        stream: Handle,
    ) -> ResultCode {
        unsafe { (self.upload_async)(destination as *mut c_void, source, bytes, stream) }
    }

    pub unsafe fn download_async(
        &self,
        destination: *mut c_void,
        source: u64,
        bytes: usize,
        stream: Handle,
    ) -> ResultCode {
        unsafe { (self.download_async)(destination, source as *mut c_void, bytes, stream) }
    }

    pub unsafe fn memcpy_device_async(
        &self,
        destination: u64,
        source: u64,
        bytes: usize,
        stream: Handle,
    ) -> ResultCode {
        unsafe {
            (self.memcpy_device_async)(
                destination as *mut c_void,
                source as *mut c_void,
                bytes,
                stream,
            )
        }
    }

    pub unsafe fn memcpy_peer_async(
        &self,
        dst_device: u64,
        dst_ordinal: c_int,
        src_device: u64,
        src_ordinal: c_int,
        bytes: usize,
        stream: Handle,
    ) -> ResultCode {
        unsafe {
            (self.memcpy_peer_async)(
                dst_device as *mut c_void,
                dst_ordinal,
                src_device as *const c_void,
                src_ordinal,
                bytes,
                stream,
            )
        }
    }

    pub unsafe fn memset_d8_async(
        &self,
        destination: u64,
        value: c_uchar,
        count: usize,
        stream: Handle,
    ) -> ResultCode {
        unsafe { (self.memset_d8_async)(destination as *mut c_void, value, count, stream) }
    }

    pub unsafe fn memset_d16_async(
        &self,
        destination: u64,
        value: u16,
        count: usize,
        stream: Handle,
    ) -> ResultCode {
        unsafe { (self.memset_d16_async)(destination as *mut c_void, value, count, stream) }
    }

    pub unsafe fn memset_d32_async(
        &self,
        destination: u64,
        value: c_uint,
        count: usize,
        stream: Handle,
    ) -> ResultCode {
        unsafe { (self.memset_d32_async)(destination as *mut c_void, value as c_int, count, stream) }
    }

    pub unsafe fn memset_d2d32_async(
        &self,
        destination: u64,
        pitch: usize,
        value: c_uint,
        width: usize,
        height: usize,
        stream: Handle,
    ) -> ResultCode {
        if let Some(memset_d2d) = self.memset_d2d32_async {
            return unsafe {
                memset_d2d(destination as *mut c_void, pitch, value, width, height, stream)
            };
        }
        // Fallback for older HIP runtimes without hipMemsetD2D32Async: issue row-by-row.
        for row in 0..height {
            let dst = destination + (row * pitch) as u64;
            let status = unsafe { self.memset_d32_async(dst, value, width, stream) };
            if status != 0 {
                return status;
            }
        }
        0
    }

    pub unsafe fn event_record(&self, event: Handle, stream: Handle) -> ResultCode {
        unsafe { (self.event_record)(event, stream) }
    }

    /// `hipStreamWaitEvent`: `stream`'s later work waits for `event`.
    pub unsafe fn stream_wait_event(&self, stream: Handle, event: Handle) -> ResultCode {
        unsafe { (self.stream_wait_event)(stream, event, 0) }
    }

    pub unsafe fn wait_value_32(
        &self,
        stream: Handle,
        address: u64,
        value: u32,
        flags: c_uint,
    ) -> Option<ResultCode> {
        self.stream_wait_value_32
            .map(|wait| unsafe { wait(stream, address as *mut c_void, value, flags, u32::MAX) })
    }

    pub unsafe fn write_value_32(
        &self,
        stream: Handle,
        address: u64,
        value: u32,
        flags: c_uint,
    ) -> Option<ResultCode> {
        self.stream_write_value_32
            .map(|write| unsafe { write(stream, address as *mut c_void, value, flags) })
    }

    #[allow(dead_code)]
    pub unsafe fn wait_value_64(
        &self,
        stream: Handle,
        address: u64,
        value: u64,
        flags: c_uint,
    ) -> Option<ResultCode> {
        self.stream_wait_value_64
            .map(|wait| unsafe { wait(stream, address as *mut c_void, value, flags, u64::MAX) })
    }

    #[allow(dead_code)]
    pub unsafe fn write_value_64(
        &self,
        stream: Handle,
        address: u64,
        value: u64,
        flags: c_uint,
    ) -> Option<ResultCode> {
        self.stream_write_value_64
            .map(|write| unsafe { write(stream, address as *mut c_void, value, flags) })
    }

    pub unsafe fn graph_launch(&self, graph: Handle, stream: Handle) -> Option<ResultCode> {
        self.graph_launch
            .map(|launch| unsafe { launch(graph, stream) })
    }
}
