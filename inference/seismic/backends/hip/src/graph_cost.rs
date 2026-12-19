//! The driver memory a HIP device's instantiated graphs hold
//! ([`GraphCost::Pooled`]), measured once per device in a process.
//!
//! Instantiating a graph and uploading it can take device memory no allocation
//! charges. Each term is a slope measured over one-node graphs and chains of
//! [`CHAIN`] nodes, using per-process VRAM accounting from Linux DRM `fdinfo`
//! when readable and falling back to device-wide `hipMemGetInfo` otherwise.

use crate::driver::{self, Edge, KernelNodeParams};
use crate::executor::Device;
use crate::HipPrograms;
use seismic_compiler::errors::ExecutionError;
use seismic_compiler::graph_cost::{GraphCensus, GraphCost};
use seismic_native_target::{ProgramEntry, ProgramSource};
use std::collections::{BTreeMap, HashMap};
use std::ffi::{c_int, c_void};
use std::sync::{Mutex, OnceLock};

/// The granules each measurement spans at least.
const SPAN: u64 = 16;
/// The nodes of each chain the node term is measured over.
const CHAIN: u64 = 1024;
/// The most units a measurement takes.
const MOST_UNITS: u64 = 1 << 14;

/// The empty HIP calibration kernel taking one 64-bit word.
const KERNEL: (&str, &str) = (
    "extern \"C\" __global__ void seismic_graph(unsigned long long seismic_word) { (void)seismic_word; }\n",
    "seismic_graph",
);

/// Conservative bound used before [`graph_cost`] measures a device's actual
/// graph memory footprint.
pub const UNMEASURED: GraphCost = GraphCost::Pooled {
    graph: 256 << 10,
    launch: 16 << 10,
    granule: 2 << 20,
};

/// Each device's measured cost ([`graph_cost`]), by ordinal.
static COSTS: Mutex<BTreeMap<u32, GraphCost>> = Mutex::new(BTreeMap::new());

/// `hipErrorNotSupported`.
const HIP_ERROR_NOT_SUPPORTED: i32 = 801;

/// Why a HIP device's driver failed the minimal graph-support probe required
/// for execution and graph-memory measurement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) enum GraphSupportError {
    MissingSymbol(&'static str),
    Unsupported(driver::DriverError),
    ProbeFailed(String),
    Busy(String),
}

/// Process-wide cache of permanent HIP graph-support probe outcomes per device
/// ordinal. Transient `Busy` results are never cached.
static GRAPH_SUPPORT: OnceLock<Mutex<HashMap<u32, Result<(), GraphSupportError>>>> =
    OnceLock::new();

/// Verify that `driver` exposes every HIP graph entry point that execution and
/// graph-memory measurement unconditionally call.
fn required_graph_symbols(driver: &driver::Driver) -> Result<(), &'static str> {
    let required: [(&'static str, bool); 9] = [
        ("hipGraphCreate", driver.graph_create.is_some()),
        (
            "hipGraphAddKernelNode",
            driver.graph_add_kernel_node.is_some(),
        ),
        (
            "hipGraphInstantiateWithFlags",
            driver.graph_instantiate.is_some(),
        ),
        ("hipGraphDestroy", driver.graph_destroy.is_some()),
        ("hipGraphExecDestroy", driver.graph_exec_destroy.is_some()),
        (
            "hipGraphExecKernelNodeSetParams",
            driver.graph_exec_kernel_node_set_params.is_some(),
        ),
        (
            "hipGraphNodeSetEnabled",
            driver.graph_node_set_enabled.is_some(),
        ),
        ("hipGraphUpload", driver.graph_upload.is_some()),
        ("hipGraphLaunch", driver.enqueue.has_graph_launch()),
    ];
    for (symbol, present) in required {
        if !present {
            return Err(symbol);
        }
    }
    Ok(())
}

fn classify_driver_error(error: driver::DriverError) -> GraphSupportError {
    if error.code == HIP_ERROR_NOT_SUPPORTED {
        GraphSupportError::Unsupported(error)
    } else if error.is_busy() {
        GraphSupportError::Busy(error.to_string())
    } else {
        GraphSupportError::ProbeFailed(error.to_string())
    }
}

fn classify_jit_error(error: driver::JitError) -> GraphSupportError {
    match error {
        driver::JitError::Driver(err) => classify_driver_error(err),
        driver::JitError::Toolchain { error: err, log } => match classify_driver_error(err) {
            GraphSupportError::ProbeFailed(detail) => {
                let log = log.trim();
                if log.is_empty() {
                    GraphSupportError::ProbeFailed(detail)
                } else {
                    GraphSupportError::ProbeFailed(format!("{detail}: {log}"))
                }
            }
            other => other,
        },
        driver::JitError::MalformedImage(detail) => GraphSupportError::ProbeFailed(detail),
    }
}

/// Exercise the minimal HIP graph lifecycle on `ordinal` in a temporary primary
/// context: compile calibration kernel with HIPRTC, load HSACO module, create
/// graph, add kernel node, instantiate, update kernel node params, toggle
/// enabled state, upload, launch, and synchronize.
fn probe_graph_support_live(ordinal: u32, gcn_arch: &str) -> Result<(), GraphSupportError> {
    let driver = driver::Driver::load().map_err(GraphSupportError::ProbeFailed)?;
    required_graph_symbols(&driver).map_err(GraphSupportError::MissingSymbol)?;
    let ordinal_c = c_int::try_from(ordinal).map_err(|_| {
        GraphSupportError::ProbeFailed(format!("ordinal {ordinal} exceeds the driver ABI"))
    })?;
    let (source, entry) = KERNEL;
    let hsaco = crate::hiprtc::compile_named(source, "seismic_graph_probe.hip", gcn_arch, &[entry])
        .map_err(|error| GraphSupportError::ProbeFailed(error.to_string()))?;
    let lowered = hsaco
        .lowered_names
        .first()
        .map(String::as_str)
        .unwrap_or(entry);
    let context = driver::Context::retain(driver, ordinal_c).map_err(classify_driver_error)?;
    let (_module, functions) =
        driver::load_module(&context, &hsaco.image, &[lowered]).map_err(classify_jit_error)?;
    let mut word = [0u8; 8];
    let mut parameters = [word.as_mut_ptr().cast::<c_void>()];
    let launch = node(functions[0], &mut parameters);
    let mut graph = driver::Graph::new(&context).map_err(classify_driver_error)?;
    graph
        .push_kernel(&launch, Edge::Complete, &[])
        .map_err(classify_driver_error)?;
    let exec = graph.instantiate().map_err(classify_driver_error)?;
    exec.set_kernel(graph.node(0), &launch)
        .map_err(classify_driver_error)?;
    exec.set_enabled(graph.node(0), false)
        .map_err(classify_driver_error)?;
    exec.set_enabled(graph.node(0), true)
        .map_err(classify_driver_error)?;
    let stream = driver::Stream::new(&context).map_err(classify_driver_error)?;
    exec.upload(&stream).map_err(classify_driver_error)?;
    exec.launch(&stream).map_err(classify_driver_error)?;
    stream
        .synchronize_direct()
        .map_err(classify_driver_error)?;
    Ok(())
}

/// Probe and cache whether `ordinal`'s HIP driver supports the graph operations
/// required by Magnitude's HIP backend.
pub(crate) fn probe_graph_support(ordinal: u32, gcn_arch: &str) -> Result<(), GraphSupportError> {
    probe_graph_support_cached(ordinal, |ord| probe_graph_support_live(ord, gcn_arch))
}

fn probe_graph_support_cached(
    ordinal: u32,
    probe: impl FnOnce(u32) -> Result<(), GraphSupportError>,
) -> Result<(), GraphSupportError> {
    let cache = GRAPH_SUPPORT.get_or_init(Mutex::default);
    {
        let guard = cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(cached) = guard.get(&ordinal) {
            return cached.clone();
        }
    }
    let outcome = probe(ordinal);
    if !matches!(outcome, Err(GraphSupportError::Busy(_))) {
        let mut guard = cache
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        guard.insert(ordinal, outcome.clone());
    }
    outcome
}

/// What graphs instantiated on `device` hold, measured on its first call in
/// the process and kept for the device's ordinal after.
pub fn graph_cost(device: &Device, programs: &HipPrograms) -> Result<GraphCost, ExecutionError> {
    let cost = {
        let mut costs = COSTS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(cost) = costs.get(&device.ordinal()) {
            *cost
        } else {
            let cost = measure(device, programs)?;
            costs.insert(device.ordinal(), cost);
            cost
        }
    };
    device.set_graph_cost(cost);
    Ok(cost)
}

fn resolve_census_bytes(
    device_cost: Option<GraphCost>,
    ordinal: u32,
    census: GraphCensus,
) -> u64 {
    let cost = device_cost.unwrap_or_else(|| {
        let costs = COSTS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        costs.get(&ordinal).copied().unwrap_or(UNMEASURED)
    });
    cost.bytes(census).map_or(u64::MAX, |bytes| bytes.device)
}

/// The driver memory graphs of `census` take on `device`, at its resolved cost
/// (supplied on opening or measured in this process), else at [`UNMEASURED`].
pub(crate) fn census_bytes(device: &Device, census: GraphCensus) -> u64 {
    resolve_census_bytes(device.resolved_graph_cost(), device.ordinal(), census)
}

/// High-water-mark accounting for instantiated graphs on a HIP device.
pub(crate) struct GraphPool {
    ordinal: u32,
    own: std::sync::Arc<dyn seismic_memory::entry::Entry>,
    context: std::sync::Arc<driver::Context>,
    state: Mutex<GraphPoolState>,
}

#[derive(Default)]
struct GraphPoolState {
    cost: Option<GraphCost>,
    live: GraphCensus,
    peak_bytes: u64,
}

impl GraphPoolState {
    fn new(cost: GraphCost) -> Self {
        Self {
            cost: Some(cost),
            live: GraphCensus::default(),
            peak_bytes: 0,
        }
    }

    fn instantiated(
        &mut self,
        census: GraphCensus,
        price_of: impl FnOnce(GraphCensus) -> u64,
    ) -> Result<Option<u64>, ExecutionError> {
        let live = self
            .live
            .plus(census)
            .ok_or_else(|| failure("the live graphs' census overflows"))?;
        let price = price_of(live);
        if price == u64::MAX {
            return Err(failure(
                "the live graphs' census prices past the address range",
            ));
        }
        self.live = live;
        if price > self.peak_bytes {
            self.peak_bytes = price;
            Ok(Some(price))
        } else {
            Ok(None)
        }
    }

    fn dropped(&mut self, census: GraphCensus) {
        let left = |live: u64, dropped: u64| {
            live.checked_sub(dropped)
                .expect("a dropped graph was counted live")
        };
        self.live = GraphCensus {
            graphs: left(self.live.graphs, census.graphs),
            launches: left(self.live.launches, census.launches),
            ..self.live
        };
    }
}

impl GraphPool {
    pub(crate) fn new(
        ordinal: u32,
        own: std::sync::Arc<dyn seismic_memory::entry::Entry>,
        context: std::sync::Arc<driver::Context>,
    ) -> Self {
        let cost = COSTS
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .get(&ordinal)
            .copied();
        let state = match cost {
            Some(cost) => GraphPoolState::new(cost),
            None => GraphPoolState::default(),
        };
        Self {
            ordinal,
            own,
            context,
            state: Mutex::new(state),
        }
    }

    pub(crate) fn set_cost(&self, cost: GraphCost) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.cost = Some(cost);
    }

    pub(crate) fn resolved_cost(&self) -> Option<GraphCost> {
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.cost
    }

    pub(crate) fn peak_bytes(&self) -> u64 {
        let state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.peak_bytes
    }

    pub(crate) fn entry(&self) -> &std::sync::Arc<dyn seismic_memory::entry::Entry> {
        &self.own
    }

    pub(crate) fn instantiated(
        &self,
        change: &seismic_memory::entry::Change,
        census: GraphCensus,
    ) -> Result<(), ExecutionError> {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let cost = state.cost;
        let ordinal = self.ordinal;
        if let Some(new_peak) =
            state.instantiated(census, |live| resolve_census_bytes(cost, ordinal, live))?
        {
            self.context.grow_graph_charge(change, &self.own, new_peak);
        }
        Ok(())
    }

    pub(crate) fn dropped(&self, census: GraphCensus) {
        let mut state = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        state.dropped(census);
    }
}

fn failure(error: impl std::fmt::Debug) -> ExecutionError {
    ExecutionError::SubmissionFailed(format!(
        "measuring the HIP graphs' driver memory: {error:?}"
    ))
}

fn node(function: driver::Handle, parameters: &mut [*mut c_void; 1]) -> KernelNodeParams {
    KernelNodeParams {
        block: [1; 3],
        extra: std::ptr::null_mut(),
        function,
        grid: [1; 3],
        parameters: parameters.as_mut_ptr(),
        shared_bytes: 0,
    }
}

fn chain(
    context: &std::sync::Arc<driver::Context>,
    launch: &KernelNodeParams,
    count: u64,
) -> Result<driver::Graph, ExecutionError> {
    let mut graph = driver::Graph::new(context).map_err(failure)?;
    for index in 0..count as usize {
        let after: &[usize] = if index == 0 { &[] } else { &[index - 1] };
        graph
            .push_kernel(launch, Edge::Complete, after)
            .map_err(failure)?;
    }
    Ok(graph)
}

fn prepared(device: &Device, graph: driver::Graph) -> Result<driver::GraphExec, ExecutionError> {
    let exec = graph.instantiate().map_err(failure)?;
    exec.upload(device.stream()).map_err(failure)?;
    device.stream().synchronize_direct().map_err(failure)?;
    Ok(exec)
}

/// What the device holds that a slope reads: this process's VRAM footprint via
/// Linux DRM `fdinfo` when readable, else `hipMemGetInfo` used bytes.
enum Holdings {
    Process([u32; 3]),
    Device,
}

impl Holdings {
    fn of(device: &Device) -> Result<Self, ExecutionError> {
        let pci = crate::profile::describe(device.ordinal())
            .map_err(failure)?
            .pci;
        if crate::rocm_smi::context_bytes(pci).is_ok() {
            Ok(Self::Process(pci))
        } else {
            Ok(Self::Device)
        }
    }

    fn read(&self, device: &Device) -> Result<u64, ExecutionError> {
        match self {
            Self::Process(pci) => crate::rocm_smi::context_bytes(*pci).map_err(failure),
            Self::Device => device
                .memory_info()
                .map(|info| info.total_bytes.saturating_sub(info.free_bytes)),
        }
    }
}

fn measure(device: &Device, programs: &HipPrograms) -> Result<GraphCost, ExecutionError> {
    let context = device.context();
    let granule = driver::allocation_granularity(context).map_err(failure)?;
    let (source, entry) = KERNEL;
    let entry = ProgramEntry::named(entry);
    let source = ProgramSource {
        text: source.to_owned(),
        entries: vec![entry.clone()],
    };
    let formed = programs
        .form(std::slice::from_ref(&source))
        .map_err(failure)?;
    let (module, position) = formed[0].program(&entry);
    let function = module.function(position);
    let mut word = [0u8; 8];
    let mut parameters = [word.as_mut_ptr().cast::<c_void>()];
    let launch = node(function, &mut parameters);
    let holdings = Holdings::of(device)?;
    let held = || holdings.read(device);
    let mut kept = Vec::new();
    let mut slope = |count: u64| -> Result<f64, ExecutionError> {
        let before = held()?;
        let mut graphs = 0u64;
        // Cap single-node graph instantiations at 256 when graphs consume
        // zero device VRAM (for example when graph metadata resides in host
        // RAM on ROCm).
        let max_graphs = if count == 1 {
            256
        } else {
            (MOST_UNITS / count).max(1)
        };
        while held()?.saturating_sub(before) < SPAN * granule && graphs < max_graphs {
            kept.push(prepared(device, chain(context, &launch, count)?)?);
            graphs += 1;
        }
        if graphs == 0 {
            return Err(failure(
                "the device's holdings grew before any graph was instantiated",
            ));
        }
        Ok(held()?.saturating_sub(before) as f64 / graphs as f64)
    };
    let first = (slope(1)?, slope(CHAIN)?);
    let second = (slope(1)?, slope(CHAIN)?);
    drop(kept);
    drop(formed);
    let (single, chained) = agreed(first, second, granule)?;
    let (graph, launch) = terms(single, chained)?;
    Ok(GraphCost::Pooled {
        graph,
        launch,
        granule,
    })
}

fn agreed(
    first: (f64, f64),
    second: (f64, f64),
    granule: u64,
) -> Result<(f64, f64), ExecutionError> {
    let agree =
        |a: f64, b: f64| (a - b).abs() <= a.max(b) / SPAN as f64 + granule as f64 / SPAN as f64;
    if !(agree(first.0, second.0) && agree(first.1, second.1)) {
        return Err(failure(format!(
            "the device's memory moved under the measurement: a one-node graph read {} then {} bytes, a chain {} then {}",
            first.0, second.0, first.1, second.1
        )));
    }
    Ok(((first.0 + second.0) / 2.0, (first.1 + second.1) / 2.0))
}

fn terms(single: f64, chained: f64) -> Result<(u64, u64), ExecutionError> {
    let node = (chained - single) / (CHAIN - 1) as f64;
    let graph = single - node;
    if graph < 0.0 || node < 0.0 {
        return Err(failure(format!(
            "{single} bytes a graph and {chained} a chain leave a negative term"
        )));
    }
    Ok((graph.round() as u64, node.round() as u64))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_negative_term_is_refused() {
        let chain = 90_000.0 + CHAIN as f64 * 8_000.0;
        assert_eq!(terms(98_000.0, chain).unwrap(), (90_000, 8_000));
        assert!(terms(chain, 98_000.0).is_err());
        assert!(terms(1_000.0, chain).is_err());
    }

    #[test]
    fn repeats_that_disagree_are_refused() {
        let granule = 2 << 20;
        let chain = 100_000.0 + CHAIN as f64 * 8_000.0;
        assert_eq!(
            agreed((100_000.0, chain), (104_000.0, chain), granule).unwrap(),
            (102_000.0, chain)
        );
        assert!(agreed((3_964_118.9, 0.0), (100_000.0, chain), granule).is_err());
        assert!(agreed((100_000.0, chain), (100_000.0, chain / 2.0), granule).is_err());
    }
}
