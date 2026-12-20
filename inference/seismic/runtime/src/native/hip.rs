//! HIP submission of native dispatch lists (mirrors `native/cuda.rs`).
//!
//! Sealed graph runs replay HIP graphs (`DirectGraph`), with timeline wait/write
//! nodes, span marks, host-gated flight accounting, fill copies on a second HIP
//! stream (`NativeStream::Fill`), and upload mirroring for discrete GPUs.

use super::graph_replays::{ReplayUpdate, Replays, Shaped, TakenGraphs, WeakDep};
use super::timeline::{TimelineAction, TimelineKind, TimelineNode, TimelineOperation};
use super::{graph_segments, DispatchList, EncodeFailure, Encoding, NativeRoute, ReplayKeys};
use crate::api::CallError;
use crate::backends::hip_buffer;
use crate::completion::{Committed, DeviceCompletion};
use crate::driver::Allocation;
use seismic_compiler::errors::ExecutionError;
use seismic_compiler::graph_cost::GraphCensus;
use seismic_hip::direct::{
    DirectBatch, DirectGraph, DirectGraphBuilder, DirectLaunch, DirectSubmission, HostWord,
};
use seismic_hip::NativeStream;
use seismic_lang::registry::BackendName;
use std::any::Any;
use std::ops::Range;
use std::sync::Arc;

/// A device's HIP graphs of sealed-plan submissions.
pub(crate) type HipReplays = Replays<DirectGraph>;

impl super::graph_replays::RecordedGraph for DirectGraph {
    fn census(&self) -> GraphCensus {
        DirectGraph::census(self)
    }
    fn idle(&self) -> Result<bool, CallError> {
        DirectGraph::idle(self).map_err(CallError::Execution)
    }
    fn updates_in_flight() -> bool {
        BackendName::Hip.graphs_update_in_flight()
    }
    fn recorded_bound() -> bool {
        false
    }
}

pub(super) fn commit_batch_error(error: ExecutionError) -> CallError {
    match error {
        ExecutionError::IssueAndCompletionFailed { issue, completion } => CallError::Unfenced {
            issue: Box::new(CallError::Execution(*issue)),
            fence: *completion,
        },
        other => CallError::Execution(other),
    }
}

fn commit_batch(batch: DirectBatch) -> Result<Committed, EncodeFailure> {
    batch
        .commit()
        .map(Committed::Hip)
        .map_err(|error| EncodeFailure::uncommitted(commit_batch_error(error)))
}

/// Encode `work` on its HIP stream (compute or fill), after `work.after` and
/// `work.after_transfers`.
pub(super) fn encode(
    device: &seismic_hip::Device,
    replays: &HipReplays,
    budget: GraphCensus,
    work: &Encoding<'_, impl DispatchList>,
) -> Result<Committed, EncodeFailure> {
    let stream = match work.queue {
        super::NativeQueue::Compute => NativeStream::Compute,
        super::NativeQueue::Fill => NativeStream::Fill,
    };
    let mut batch = if work.timed.is_some() {
        DirectBatch::timed(device, stream)
    } else if work.observed {
        DirectBatch::new(device, stream)
    } else {
        DirectBatch::unobserved(device, stream)
    }
    .map_err(|error| EncodeFailure::uncommitted(CallError::Execution(error)))?;

    follow_fences(&mut batch, work.after)
        .map_err(|error| EncodeFailure::uncommitted(CallError::Execution(error)))?;

    for sync in work.after_transfers {
        if sync.id().device_id != work.device_id {
            return Err(EncodeFailure::uncommitted(CallError::Execution(
                ExecutionError::SubmissionFailed(format!(
                    "transfer sync {:?} belongs to device {}, not HIP device {}",
                    sync.id(),
                    sync.id().device_id,
                    work.device_id,
                )),
            )));
        }
        let Some(event) = sync.hip_event() else {
            return Err(EncodeFailure::uncommitted(CallError::Execution(
                ExecutionError::SubmissionFailed(format!(
                    "transfer sync {:?} is not backed by a HIP event",
                    sync.id(),
                )),
            )));
        };
        batch
            .follow_event(&event)
            .map_err(|error| EncodeFailure::uncommitted(CallError::Execution(error)))?;
    }

    let issued = issue(&mut batch, device, replays, budget, work);
    let no_sync = batch.is_host_gated();
    match issued {
        Ok(()) => {
            if no_sync {
                batch
                    .commit_no_sync()
                    .map(Committed::Hip)
                    .map_err(|fence| {
                        std::mem::forget(Arc::clone(work.retained));
                        EncodeFailure::uncommitted(CallError::Unfenced {
                            issue: Box::new(CallError::Execution(fence.clone())),
                            fence,
                        })
                    })
            } else {
                commit_batch(batch)
            }
        }
        Err(error) => {
            let abandoned = if no_sync {
                batch.abandon_no_sync()
            } else {
                batch.abandon()
            };
            Err(match abandoned {
                Ok(fenced) => EncodeFailure {
                    error,
                    committed: fenced.map(Committed::Hip),
                },
                Err(fence) => {
                    if no_sync {
                        std::mem::forget(Arc::clone(work.retained));
                    }
                    EncodeFailure::uncommitted(CallError::Unfenced {
                        issue: Box::new(error),
                        fence,
                    })
                }
            })
        }
    }
}

/// Encode ordered moves (`super::moves`) on the compute stream.
pub(super) fn encode_moves_with(
    device: &seismic_hip::Device,
    after: &[Arc<dyn DeviceCompletion>],
    steps: &[super::moves::MoveStep<'_>],
    mode: super::moves::MoveSubmitMode,
    address: impl Fn(&Arc<Allocation>, u64) -> u64,
) -> Result<Option<Committed>, ExecutionError> {
    use super::moves::{MoveStep, MoveSubmitMode};
    let _no_host_gated = match mode {
        MoveSubmitMode::IfUnheld => match device.try_drain_host_gated_flights() {
            Some(guard) => Some(guard),
            None => return Ok(None),
        },
        MoveSubmitMode::Normal | MoveSubmitMode::NoHeldWait => None,
    };
    let copies_only = !steps.iter().any(|step| matches!(step, MoveStep::Word { .. }));
    let mut batch = DirectBatch::unobserved(device, NativeStream::Compute)?;
    follow_fences(&mut batch, after)?;
    for (index, step) in steps.iter().enumerate() {
        let issued = match *step {
            MoveStep::Copy {
                source,
                source_offset,
                destination,
                destination_offset,
                bytes,
            } => batch.copy(
                address(destination, destination_offset),
                address(source, source_offset),
                bytes,
            ),
            MoveStep::Word {
                destination,
                offset,
                value,
            } => batch.write_u64(address(destination, offset), value),
        };
        if let Err(error) = issued {
            if index == 0 {
                drop(batch.abandon());
                return Err(error);
            }
            if copies_only {
                match batch.abandon() {
                    Ok(Some(submission)) => {
                        if submission.finish().is_err() {
                            let _ = device.drain();
                        }
                    }
                    Ok(None) => {}
                    Err(_) => {
                        let _ = device.drain();
                    }
                }
                return Err(error);
            }
            panic!(
                "invariant violated: ordered moves failed after {index} of them were issued: {error}"
            );
        }
    }
    let committed = match batch.commit() {
        Ok(committed) => committed,
        Err(error) if copies_only => return Err(error),
        Err(error) => {
            panic!(
                "invariant violated: ordered moves were issued but their end was not recorded: {error}"
            );
        }
    };
    Ok(Some(Committed::Hip(committed)))
}

/// Encode a batch of H2D and D2D copies on `NativeStream::Fill`.
pub(super) fn encode_fill_copies(
    device: &seismic_hip::Device,
    after: &[Arc<dyn DeviceCompletion>],
    runs: &[super::FillCopyRun<'_>],
) -> Result<Committed, EncodeFailure> {
    enum CheckedCopy {
        Upload {
            source: *const u8,
            destination: u64,
            bytes: u64,
        },
        Within {
            source: u64,
            destination: u64,
            bytes: u64,
        },
    }
    let refused = |why: &str| {
        EncodeFailure::uncommitted(CallError::Execution(ExecutionError::SubmissionFailed(
            why.into(),
        )))
    };
    let mut checked = Vec::with_capacity(runs.len());
    for run in runs {
        if run.bytes == 0 {
            continue;
        }
        let src_buf = hip_buffer(run.source.allocation());
        let dst_buf = hip_buffer(run.destination.allocation());
        let src_off = run.source.byte_offset() + run.source_offset;
        let dst_off = run.destination.byte_offset() + run.destination_offset;
        let dst_ptr = dst_buf.pointer() + dst_off;
        let src_host = run.source.allocation().storage().host_address();
        let dst_host = run.destination.allocation().storage().host_address();
        match (src_host, dst_host) {
            (Some(mapped), None) => {
                let offset = usize::try_from(src_off)
                    .map_err(|_| refused("fill copy source offset exceeds host address space"))?;
                let source = unsafe { mapped.as_ptr().add(offset) };
                checked.push(CheckedCopy::Upload {
                    source,
                    destination: dst_ptr,
                    bytes: run.bytes,
                });
            }
            (None, None) => {
                checked.push(CheckedCopy::Within {
                    source: src_buf.pointer() + src_off,
                    destination: dst_ptr,
                    bytes: run.bytes,
                });
            }
            (_, Some(_)) => {
                return Err(refused("fill DMA destination must be device memory"));
            }
        }
    }
    let mut batch = DirectBatch::unobserved(device, NativeStream::Fill)
        .map_err(|error| EncodeFailure::uncommitted(CallError::Execution(error)))?;
    follow_fences(&mut batch, after)
        .map_err(|error| EncodeFailure::uncommitted(CallError::Execution(error)))?;
    for step in checked {
        let issued = match step {
            CheckedCopy::Upload {
                source,
                destination,
                bytes,
            } => unsafe { batch.upload(destination, source, bytes) },
            CheckedCopy::Within {
                source,
                destination,
                bytes,
            } => batch.copy(destination, source, bytes),
        };
        if let Err(error) = issued {
            let error = CallError::Execution(error);
            return Err(match batch.abandon() {
                Ok(fenced) => EncodeFailure {
                    error,
                    committed: fenced.map(Committed::Hip),
                },
                Err(fence) => EncodeFailure::uncommitted(CallError::Unfenced {
                    issue: Box::new(error),
                    fence,
                }),
            });
        }
    }
    commit_batch(batch)
}

/// Encode a single H2D upload mirror copy on `NativeStream::Compute`.
pub(super) fn encode_upload_mirror(
    device: &seismic_hip::Device,
    after: &[Arc<dyn DeviceCompletion>],
    host: &Allocation,
    device_alloc: &Allocation,
    bytes: u64,
) -> Result<Committed, EncodeFailure> {
    let src_host = host
        .storage()
        .host_address()
        .expect("upload mirror source is pinned host memory")
        .as_ptr()
        .cast_const();
    let dst_ptr = hip_buffer(device_alloc).pointer();
    let mut batch = DirectBatch::unobserved(device, NativeStream::Compute)
        .map_err(|error| EncodeFailure::uncommitted(CallError::Execution(error)))?;
    follow_fences(&mut batch, after)
        .map_err(|error| EncodeFailure::uncommitted(CallError::Execution(error)))?;
    if let Err(error) = unsafe { batch.upload(dst_ptr, src_host, bytes) } {
        let error = CallError::Execution(error);
        return Err(match batch.abandon() {
            Ok(fenced) => EncodeFailure {
                error,
                committed: fenced.map(Committed::Hip),
            },
            Err(fence) => EncodeFailure::uncommitted(CallError::Unfenced {
                issue: Box::new(error),
                fence,
            }),
        });
    }
    commit_batch(batch)
}

struct Segment<'l> {
    work: SegmentWork<'l>,
    boundary: usize,
}

enum SegmentWork<'l> {
    Empty,
    Direct {
        calls: Range<usize>,
        host_gated: bool,
    },
    Graphed(GraphedSegment<'l>),
}

struct GraphedSegment<'l> {
    calls: Range<usize>,
    words: Vec<(&'l HostWord, u32)>,
    shaped: Shaped,
    identity: u64,
}

fn issue(
    batch: &mut DirectBatch,
    device: &seismic_hip::Device,
    replays: &HipReplays,
    budget: GraphCensus,
    work: &Encoding<'_, impl DispatchList>,
) -> Result<(), CallError> {
    let Encoding {
        list,
        repetitions,
        retained,
        leading_copies,
        ..
    } = *work;
    let issue_leading_copies = |batch: &mut DirectBatch| -> Result<(), CallError> {
        for copy in leading_copies {
            if copy.bytes == 0 {
                continue;
            }
            let src_ptr = hip_buffer(&copy.source).pointer() + copy.source_offset;
            let dst_ptr = hip_buffer(&copy.destination).pointer() + copy.destination_offset;
            batch
                .copy(dst_ptr, src_ptr, copy.bytes)
                .map_err(CallError::Execution)?;
        }
        Ok(())
    };
    let timed = work.timed.is_some();
    let encoded = list.encoded();
    if timed
        && list
            .runs()
            .is_some_and(|runs| runs.iter().any(|run| segment_is_host_gated(run, &run.calls)))
    {
        batch.mark_host_gated();
    }
    match list.runs().filter(|_| !timed) {
        Some(runs) => {
            let keys = ReplayKeys {
                runs,
                encoded: None,
            };
            let (segments, _taken_guard) =
                plan_segments(device, replays, budget, list, &keys, &encoded, retained)?;
            issue_leading_copies(batch)?;
            for _ in 0..repetitions {
                for segment in &segments {
                    match &segment.work {
                        SegmentWork::Empty => {}
                        SegmentWork::Direct { calls, host_gated } => {
                            if *host_gated {
                                batch.mark_host_gated();
                            }
                            launch_direct_segment(batch, list, calls.clone(), &encoded)?
                        }
                        SegmentWork::Graphed(graph) => {
                            replay_segment(batch, device, replays, list, &keys, &encoded, graph)?
                        }
                    }
                    stamps(batch, list.stamps(segment.boundary))?;
                    timelines(batch, list.timelines(segment.boundary))?;
                }
            }
        }
        None => {
            let segments = graph_segments(list, None);
            issue_leading_copies(batch)?;
            for _ in 0..repetitions {
                for (calls, boundary) in &segments {
                    launch(batch, list, calls.clone(), &encoded)?;
                    stamps(batch, list.stamps(*boundary))?;
                    timelines(batch, list.timelines(*boundary))?;
                }
            }
        }
    }
    Ok(())
}

fn segment_is_host_gated(run: &super::PlanRun, calls: &Range<usize>) -> bool {
    let start = run.calls.start;
    run.timelines.iter().any(|&(position, node)| {
        let at = start + position;
        matches!(node, TimelineNode::Wait | TimelineNode::Park) && calls.contains(&at)
    })
}

fn plan_segments<'l, 'r>(
    device: &seismic_hip::Device,
    replays: &'r HipReplays,
    budget: GraphCensus,
    list: &'l impl DispatchList,
    keys: &ReplayKeys<'_>,
    encoded: &[Vec<bool>],
    retained: &Arc<dyn Any + Send + Sync>,
) -> Result<(Vec<Segment<'l>>, TakenGraphs<'r, DirectGraph>), CallError> {
    enum Pending<'l> {
        Empty,
        Direct {
            calls: Range<usize>,
            host_gated: bool,
        },
        Graphed {
            calls: Range<usize>,
            words: Vec<(&'l HostWord, u32)>,
            host_gated: bool,
        },
    }

    let raw = graph_segments(list, Some(&keys.runs));
    let mut pending = Vec::with_capacity(raw.len());
    let mut graphed_layouts = Vec::new();
    let mut shaped_graphs = Vec::new();
    for (calls, boundary) in raw {
        let work = if calls.is_empty() {
            Pending::Empty
        } else if keys.launched(&calls) {
            assert!(
                !keys.run(&calls).holds_timelines,
                "a direct (launched) run must not hold timelines inside an unsplit segment"
            );
            let host_gated = segment_is_host_gated(keys.run(&calls), &calls);
            Pending::Direct { calls, host_gated }
        } else {
            let run = keys.run(&calls);
            assert_eq!(calls, run.calls, "a graphed run is one graph");
            let words = held_operations(list, keys, &calls);
            let host_gated = segment_is_host_gated(run, &calls);
            shaped_graphs.push(shaped(list, keys, &calls, encoded, &words));
            graphed_layouts.push(&run.graph);
            Pending::Graphed {
                calls,
                words,
                host_gated,
            }
        };
        pending.push((work, boundary));
    }
    let graph_cost = graphed_layouts
        .first()
        .map_or(seismic_compiler::graph_cost::GraphCost::None, |layout| {
            super::graph::layout_graph_cost_and_census(layout).0
        });
    let (taken, guard) = replays.record_or_direct(
        &shaped_graphs,
        budget,
        graph_cost,
        |index| super::graph::layout_graph_cost_and_census(graphed_layouts[index]).1,
        retained,
        || device.drain().map_err(CallError::Execution),
        |index| {
            let (key, graph) = super::graph::record_hip_layout(graphed_layouts[index])
                .map_err(CallError::Execution)?;
            assert_eq!(key, shaped_graphs[index].key, "a run's graph is its layout's");
            Ok(graph)
        },
    )?;
    let mut resolved = shaped_graphs.into_iter().zip(taken);
    let segments = pending
        .into_iter()
        .map(|(work, boundary)| {
            let work = match work {
                Pending::Empty => SegmentWork::Empty,
                Pending::Direct { calls, host_gated } => SegmentWork::Direct { calls, host_gated },
                Pending::Graphed {
                    calls,
                    words,
                    host_gated,
                } => {
                    let (shaped, identity) = resolved
                        .next()
                        .expect("one resolved entry per graphed segment");
                    match identity {
                        Some(identity) => SegmentWork::Graphed(GraphedSegment {
                            calls,
                            words,
                            shaped,
                            identity,
                        }),
                        None => SegmentWork::Direct { calls, host_gated },
                    }
                }
            };
            Segment { work, boundary }
        })
        .collect();
    debug_assert!(resolved.next().is_none());
    Ok((segments, guard))
}

fn replay_segment(
    batch: &mut DirectBatch,
    device: &seismic_hip::Device,
    replays: &HipReplays,
    list: &impl DispatchList,
    keys: &ReplayKeys<'_>,
    encoded: &[Vec<bool>],
    segment: &GraphedSegment<'_>,
) -> Result<(), CallError> {
    replays.replay_with_deps(
        &segment.shaped,
        segment.identity,
        || collect_segment_deps(list, keys, &segment.calls),
        |graph, update| {
            if update == ReplayUpdate::Launches {
                bind_launches(device, graph, list, keys, &segment.calls, encoded)?;
            }
            assert_eq!(
                segment.words.len(),
                graph.words(),
                "a run's timeline nodes are its graph's words"
            );
            for (index, &(word, value)) in segment.words.iter().enumerate() {
                graph
                    .bind_word(index, word, value)
                    .map_err(CallError::Execution)?;
            }
            Ok(())
        },
        |graph| batch.replay(graph).map_err(CallError::Execution),
    )
}

fn bind_launches(
    device: &seismic_hip::Device,
    graph: &mut DirectGraph,
    list: &impl DispatchList,
    keys: &ReplayKeys<'_>,
    calls: &Range<usize>,
    encoded: &[Vec<bool>],
) -> Result<(), CallError> {
    if keys.run(calls).mirrors_upload && !calls.is_empty() {
        match list.upload_mirror(calls.start) {
            Some((host, device_alloc, bytes)) => {
                let src_host = host
                    .storage()
                    .host_address()
                    .expect("upload mirror source is pinned host memory")
                    .as_ptr()
                    .cast_const();
                let dst_device = hip_buffer(device_alloc).pointer();
                graph
                    .bind_upload(
                        device_alloc.identity(),
                        dst_device,
                        host.identity(),
                        src_host,
                        bytes,
                    )
                    .map_err(CallError::Execution)?;
            }
            None => graph.disable_upload().map_err(CallError::Execution)?,
        }
    }
    let form = keys.form(calls);
    let mut node = 0;
    each_launch(list, calls.clone(), encoded, |index, ordinal, launch, runs| {
        if !holds(form[index - calls.start], ordinal) {
            assert!(
                launch.is_none_or(|launch| launch.is_empty()),
                "a run makes only non-empty launches its layout's graph holds"
            );
            return Ok(());
        }
        match launch {
            Some(launch) => graph.bind(device, node, launch, runs)?,
            None => graph.disable(node)?,
        }
        node += 1;
        Ok(())
    })
    .map_err(CallError::Execution)?;
    assert_eq!(node, graph.nodes(), "a shape's launches are its graph's nodes");
    let stamped = keys
        .stamps(list, calls)
        .into_iter()
        .map(|stamp| (hip_stamps(stamp), stamp.mark));
    graph
        .sample(&stamped.collect::<Vec<_>>())
        .map_err(CallError::Execution)
}

pub(super) fn timeline_nodes(node: TimelineNode) -> u64 {
    const _: () = assert!(BackendName::Hip.parks_in_kernels());
    match node {
        TimelineNode::Wait => 1,
        TimelineNode::Signal => 2,
        TimelineNode::Park | TimelineNode::Publish => 0,
    }
}

fn held_boundaries(keys: &ReplayKeys<'_>, calls: &Range<usize>) -> Vec<usize> {
    let mut boundaries = keys
        .run(calls)
        .held_timelines(calls)
        .filter(|&(_, node)| timeline_nodes(node) != 0)
        .map(|(at, _)| at)
        .collect::<Vec<_>>();
    boundaries.dedup();
    boundaries
}

fn held_operations<'l>(
    list: &'l impl DispatchList,
    keys: &ReplayKeys<'_>,
    calls: &Range<usize>,
) -> Vec<(&'l HostWord, u32)> {
    held_boundaries(keys, calls)
        .into_iter()
        .flat_map(|boundary| list.timelines(boundary))
        .map(hip_timeline_word)
        .collect()
}

fn launch_direct_segment(
    batch: &mut DirectBatch,
    list: &impl DispatchList,
    calls: Range<usize>,
    encoded: &[Vec<bool>],
) -> Result<(), CallError> {
    let mut start = calls.start;
    for boundary in calls.start + 1..calls.end {
        if !list.stamps(boundary).is_empty() || !list.timelines(boundary).is_empty() {
            launch(batch, list, start..boundary, encoded)?;
            stamps(batch, list.stamps(boundary))?;
            timelines(batch, list.timelines(boundary))?;
            start = boundary;
        }
    }
    launch(batch, list, start..calls.end, encoded)
}

pub(super) fn launch_on_transfer(
    queue: &seismic_hip::transfer::TransferQueue,
    value: u32,
    wait_events: &[Arc<seismic_hip::PooledEvent>],
    record_event: bool,
    list: &impl DispatchList,
) -> Result<Option<Arc<seismic_hip::PooledEvent>>, seismic_hip::transfer::CopyError> {
    let encoded: Vec<Vec<bool>> = (0..list.count())
        .map(|index| {
            let mut buffers = Vec::new();
            let dispatch = list.dispatch(index, &mut buffers);
            (0..dispatch.launches.len())
                .map(|ordinal| list.encodes(index, ordinal))
                .collect()
        })
        .collect();
    queue
        .with_direct_batch_signaled(value, wait_events, record_event, |batch| {
            launch(batch, list, 0..list.count(), &encoded).map_err(|err| match err {
                CallError::Execution(e) => e,
                other => ExecutionError::SubmissionFailed(other.to_string()),
            })
        })
        .map(|((), event)| event)
}

fn launch(
    batch: &mut DirectBatch,
    list: &impl DispatchList,
    calls: Range<usize>,
    encoded: &[Vec<bool>],
) -> Result<(), CallError> {
    let (mut buffers, mut typed) = (Vec::new(), Vec::new());
    for index in calls {
        if let Some((host, device_alloc, bytes)) = list.upload_mirror(index) {
            let src_host = host
                .storage()
                .host_address()
                .expect("upload mirror source is pinned host memory")
                .as_ptr()
                .cast_const();
            let dst_device = hip_buffer(device_alloc).pointer();
            unsafe { batch.upload(dst_device, src_host, bytes) }.map_err(CallError::Execution)?;
        }
        call_launches(list, index, &mut buffers, &mut typed, |ordinal, launch| {
            let runs = launch.is_some_and(|launch| encoded[index][ordinal] && !launch.is_empty());
            match launch.filter(|_| runs) {
                Some(launch) => batch.launch(launch),
                None => {
                    batch.skip();
                    Ok(())
                }
            }
        })
        .map_err(CallError::Execution)?;
    }
    Ok(())
}

fn shaped(
    list: &impl DispatchList,
    keys: &ReplayKeys<'_>,
    calls: &Range<usize>,
    encoded: &[Vec<bool>],
    words: &[(&HostWord, u32)],
) -> Shaped {
    let mut launch_bound = Vec::with_capacity(64);
    launch_bound.push(keys.plan(calls));
    if keys.run(calls).mirrors_upload && !calls.is_empty() {
        let (host_id, src_host, dev_id, dst_device, bytes) = match list.upload_mirror(calls.start) {
            Some((host, device_alloc, bytes)) => (
                host.identity(),
                host.storage()
                    .host_address()
                    .expect("upload mirror source is pinned host memory")
                    .as_ptr() as u64,
                device_alloc.identity(),
                hip_buffer(device_alloc).pointer(),
                bytes,
            ),
            None => (0, 0, 0, 0, 0),
        };
        launch_bound.extend([host_id, src_host, dev_id, dst_device, bytes]);
    }
    for index in calls.clone() {
        let mut mask = 0u64;
        for (ordinal, &runs) in encoded[index].iter().enumerate() {
            if runs {
                mask |= 1u64 << ordinal;
            }
        }
        launch_bound.push(mask);
    }
    extend_buffer_bindings(list, calls.clone(), &mut launch_bound, |_| {});
    let stamps = keys.stamps(list, calls);
    launch_bound.push(stamps.first().map_or(0, |stamp| hip_stamps(stamp).identity()));
    let word_bound = words
        .iter()
        .flat_map(|&(word, value)| [word.identity(), word.device_address(), u64::from(value)])
        .collect();
    keys.shaped(
        calls,
        keys.form(calls).iter().copied(),
        launch_bound,
        word_bound,
        Vec::new(),
    )
}

fn collect_segment_deps(
    list: &impl DispatchList,
    keys: &ReplayKeys<'_>,
    calls: &Range<usize>,
) -> Vec<WeakDep> {
    let mut deps: Vec<WeakDep> = Vec::new();
    let mut seen_deps: std::collections::HashSet<usize> = std::collections::HashSet::new();
    let mut push_dep = |dep: WeakDep| {
        let addr = dep.as_ptr() as *const () as usize;
        if seen_deps.insert(addr) {
            deps.push(dep);
        }
    };
    if keys.run(calls).mirrors_upload && !calls.is_empty() {
        if let Some((host, device_alloc, _)) = list.upload_mirror(calls.start) {
            push_dep(host.weak());
            push_dep(device_alloc.weak());
        }
    }
    if !list.collect_run_deps(calls.clone(), &mut push_dep) {
        let mut scratch = Vec::new();
        extend_buffer_bindings(list, calls.clone(), &mut scratch, &mut push_dep);
    }
    for stamp in keys.stamps(list, calls) {
        push_dep(Arc::downgrade(&stamp.stamps) as WeakDep);
    }
    for boundary in held_boundaries(keys, calls) {
        for operation in list.timelines(boundary) {
            push_dep(Arc::downgrade(&operation.timeline) as WeakDep);
        }
    }
    deps
}

fn holds(word: u64, ordinal: usize) -> bool {
    word & (1 << ordinal) != 0
}

fn record<L: DispatchList>(
    device: &seismic_hip::Device,
    lists: &[L],
    calls: Range<usize>,
    form: &[u64],
    marks: &[usize],
    timelines: &[(usize, TimelineNode)],
    placeholder: &HostWord,
    upload_placeholder_device: Option<u64>,
) -> Result<DirectGraph, ExecutionError> {
    let encoded = lists[0].encoded();
    let mut builder = DirectGraphBuilder::new(device)?;
    if let Some(dst_device) = upload_placeholder_device {
        builder.upload(dst_device, placeholder.host_pointer(), 4)?;
    }
    let mut dag = super::hazard::DagOrder::default();
    let mut buffers = Vec::new();
    let mut reaches = Vec::new();
    let mut accesses = Vec::new();
    let mut after = Vec::new();
    let mut nodes = 0usize;
    let mut marks = marks.iter().peekable();
    let mut timelines = timelines.iter().peekable();
    for index in calls {
        while marks.next_if_eq(&&index).is_some() {
            builder.mark()?;
            dag.reset(nodes);
        }
        let mut parked_call = false;
        while let Some((_, node)) = timelines.next_if(|(at, _)| *at == index) {
            match node {
                TimelineNode::Wait => {
                    builder.wait_word(placeholder, 0)?;
                    dag.reset(nodes);
                }
                TimelineNode::Signal => {
                    builder.write_word(placeholder, 0)?;
                    dag.reset(nodes);
                }
                TimelineNode::Park => {
                    parked_call = true;
                    builder.mark_host_gated();
                }
                TimelineNode::Publish => {}
            }
        }
        if form[index] == 0 {
            continue;
        }
        accesses.clear();
        for list in lists {
            buffers.clear();
            let dispatch = list.dispatch(index, &mut buffers);
            reaches.clear();
            list.reaches(index, &mut reaches);
            super::hazard::dispatch_accesses(&dispatch, &reaches, &mut accesses);
        }
        for ordinal in (0..u64::BITS as usize).filter(|&ordinal| holds(form[index], ordinal)) {
            let alone = parked_call
                || lists.iter().any(|list| {
                    buffers.clear();
                    let dispatch = list.dispatch(index, &mut buffers);
                    dispatch.launches[ordinal].is_some_and(|launch| launch.barrier.is_some())
                });
            dag.place_next(nodes, &accesses, alone, &mut after);
            let added = lists
                .iter()
                .enumerate()
                .find_map(|(made, list)| {
                    with_launch(list, index, ordinal, |launch| {
                        if launch.is_empty() {
                            return None;
                        }
                        let runs = made == 0 && encoded[index][ordinal];
                        Some(builder.launch(launch, &after, runs))
                    })
                    .flatten()
                })
                .expect("a layout's graph holds only non-empty launches a plan of it makes");
            added?;
            nodes += 1;
        }
    }
    builder.instantiate()
}

fn assert_device_idle(device: &seismic_hip::Device) -> Result<(), ExecutionError> {
    let (compute_idle, fill_idle) = device.idle_streams()?;
    assert!(
        compute_idle && fill_idle,
        "a graph is recorded only with no device work queued (compute_idle={compute_idle}, fill_idle={fill_idle})"
    );
    Ok(())
}

pub(super) fn record_run<L: DispatchList>(
    device: &seismic_hip::Device,
    lists: &[L],
    placeholder: &Allocation,
) -> Result<(Vec<u64>, DirectGraph), ExecutionError> {
    assert_device_idle(device)?;
    let list = &lists[0];
    let runs = list.runs().expect("a recorded graph is a sealed plan's");
    let form = runs[0].graph.form.clone();
    let mirrors_upload = runs[0].mirrors_upload;
    let keys = ReplayKeys {
        runs,
        encoded: None,
    };
    let calls = 0..list.count();
    let key = run_key(lists);
    let marks = keys.marks(&calls).collect::<Vec<_>>();
    let mut timelines: Vec<_> = keys.run(&calls).held_timelines(&calls).collect();
    if keys
        .run(&calls)
        .timelines
        .iter()
        .any(|&(pos, node)| pos == 0 && node == TimelineNode::Park)
    {
        timelines.insert(0, (calls.start, TimelineNode::Park));
    }
    let upload_placeholder_device =
        (mirrors_upload && !calls.is_empty()).then(|| hip_buffer(placeholder).pointer());
    let graph = record(
        device,
        lists,
        calls,
        &form,
        &marks,
        &timelines,
        device.placeholder_word(),
        upload_placeholder_device,
    )?;
    Ok((key, graph))
}

pub(super) fn run_key<L: DispatchList>(lists: &[L]) -> Vec<u64> {
    let list = &lists[0];
    let keys = ReplayKeys {
        runs: list.runs().expect("a recorded graph is a sealed plan's"),
        encoded: None,
    };
    shaped(list, &keys, &(0..list.count()), &list.encoded(), &[]).key
}

fn follow_fences(
    batch: &mut DirectBatch,
    after: &[Arc<dyn DeviceCompletion>],
) -> Result<(), ExecutionError> {
    for fence in after {
        batch.follow(hip_submission(fence.as_ref()))?;
    }
    Ok(())
}

pub(super) fn hip_submission(fence: &dyn DeviceCompletion) -> &DirectSubmission {
    let route = fence.native().expect("a native queue's fence is native work");
    let Committed::Hip(submission) = route.committed() else {
        unreachable!("one device's native work is of its backend");
    };
    submission
}

fn hip_word_for(timeline: &super::timeline::TimelineInner, action: TimelineAction) -> &HostWord {
    let TimelineKind::Hip(timeline) = timeline.kind() else {
        unreachable!("a run binds timelines of its own device");
    };
    match action {
        TimelineAction::Wait => &timeline.gate,
        TimelineAction::Signal => &timeline.reached,
    }
}

fn hip_timeline_word(operation: &TimelineOperation) -> (&HostWord, u32) {
    (
        hip_word_for(&operation.timeline, operation.action),
        operation.value as u32,
    )
}

fn hip_stamps(stamp: &super::spans::Stamp) -> &seismic_hip::direct::Stamps {
    let super::spans::Stamps::Hip(stamps) = &*stamp.stamps else {
        unreachable!("a run's stamps are of its own device");
    };
    stamps
}

fn stamps(batch: &mut DirectBatch, stamps: &[super::spans::Stamp]) -> Result<(), CallError> {
    for stamp in stamps {
        batch
            .stamp(hip_stamps(stamp), stamp.mark)
            .map_err(CallError::Execution)?;
    }
    Ok(())
}

fn timelines(batch: &mut DirectBatch, operations: &[TimelineOperation]) -> Result<(), CallError> {
    for operation in operations {
        let (word, value) = hip_timeline_word(operation);
        match operation.action {
            TimelineAction::Wait => batch.wait_word(word, value),
            TimelineAction::Signal => batch.write_word(word, value),
        }
        .map_err(CallError::Execution)?;
    }
    Ok(())
}

fn each_launch(
    list: &impl DispatchList,
    calls: Range<usize>,
    encoded: &[Vec<bool>],
    mut visit: impl FnMut(usize, usize, Option<&DirectLaunch<'_>>, bool) -> Result<(), ExecutionError>,
) -> Result<(), ExecutionError> {
    let (mut buffers, mut typed) = (Vec::new(), Vec::new());
    for index in calls {
        call_launches(list, index, &mut buffers, &mut typed, |ordinal, launch| {
            let runs = launch.is_some_and(|launch| encoded[index][ordinal] && !launch.is_empty());
            visit(index, ordinal, launch, runs)
        })?;
    }
    Ok(())
}

fn with_launch<R>(
    list: &impl DispatchList,
    index: usize,
    ordinal: usize,
    make: impl FnOnce(&DirectLaunch<'_>) -> R,
) -> Option<R> {
    let mut make = Some(make);
    let mut made = None;
    call_launches(list, index, &mut Vec::new(), &mut Vec::new(), |at, launch| {
        if at == ordinal {
            made = launch.map(|launch| make.take().expect("a call's launch is visited once")(launch));
        }
        Ok::<_, std::convert::Infallible>(())
    })
    .unwrap_or_else(|never| match never {});
    made
}

fn call_launches<'s, E>(
    list: &'s impl DispatchList,
    index: usize,
    buffers: &mut Vec<(&'s Allocation, u64)>,
    typed: &mut Vec<(&'s seismic_hip::Buffer, u64)>,
    mut visit: impl FnMut(usize, Option<&DirectLaunch<'_>>) -> Result<(), E>,
) -> Result<(), E> {
    buffers.clear();
    let dispatch = list.dispatch(index, buffers);
    let NativeRoute::Hip { launches, .. } = &dispatch.kernel.route else {
        unreachable!("one device has one native route");
    };
    typed.clear();
    typed.extend(
        buffers
            .iter()
            .map(|(allocation, offset)| (hip_buffer(allocation), *offset)),
    );
    let scalars = dispatch
        .kernel
        .scalar_slots()
        .map(|slots| (hip_buffer(slots), 0));
    for (ordinal, launch) in dispatch.launches.iter().enumerate() {
        let Some(launch) = launch else {
            visit(ordinal, None)?;
            continue;
        };
        let (module, function) = launches.launch(ordinal);
        visit(
            ordinal,
            Some(&DirectLaunch {
                module,
                function,
                buffers: typed,
                words: super::word_bytes(dispatch.words),
                scalar_results: scalars,
                grid: launch.groups,
                block: launch.threads,
                shared_bytes: launch.shared_bytes,
            }),
        )?;
    }
    Ok(())
}

pub(super) fn launch_structure(geometry: &[Option<super::LaunchGeometry>], into: &mut Vec<u64>) {
    assert!(geometry.len() <= 64, "a call declares at most 64 launches");
    into.push(
        geometry
            .iter()
            .enumerate()
            .filter(|(_, launch)| launch.is_some_and(|launch| !launch.is_empty()))
            .fold(0, |made, (ordinal, _)| made | 1 << ordinal),
    );
}

fn extend_buffer_bindings(
    list: &impl DispatchList,
    calls: Range<usize>,
    into: &mut Vec<u64>,
    mut push_dep: impl FnMut(WeakDep),
) {
    let mut buffers: Vec<(&Allocation, u64)> = Vec::new();
    let mut views: Vec<(u64, Option<(u64, WeakDep)>)> = Vec::new();
    for index in calls {
        buffers.clear();
        views.clear();
        let dispatch = list.dispatch(index, &mut buffers);
        list.buffer_views(index, &mut views);
        for (i, &(allocation, offset)) in buffers.iter().enumerate() {
            push_dep(allocation.weak());
            let (view_bytes, suballoc_id) = match views.get(i) {
                Some((bytes, Some((lease_id, dep)))) => {
                    push_dep(dep.clone());
                    (*bytes, *lease_id)
                }
                Some((bytes, None)) => (*bytes, 0),
                None => (allocation.bytes(), 0),
            };
            into.extend([
                allocation.identity(),
                suballoc_id,
                offset,
                view_bytes,
                hip_buffer(allocation).pointer() + offset,
            ]);
        }
        if let Some(slots) = dispatch.kernel.scalar_slots() {
            push_dep(slots.weak());
            into.extend([
                slots.identity(),
                slots.bytes(),
                hip_buffer(slots).pointer(),
            ]);
        }
    }
}
