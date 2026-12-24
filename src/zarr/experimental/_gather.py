"""Read many lazy views of zarr arrays in one call."""

from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from itertools import chain, islice
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from numpy.lib.array_utils import byte_bounds

from zarr.abc.codec import CodecPipeline
from zarr.codecs.sharding import _in_chunk_worker
from zarr.core._gather import _chunk_jobs, _interleave
from zarr.core.codec_pipeline import FusedCodecPipeline, _resolve_max_workers
from zarr.core.common import concurrent_foreach
from zarr.core.config import config as zarr_config
from zarr.core.sync import sync
from zarr.experimental.lazy import AsyncLazyArray, _execute_plan, _lazy_array_type, _source_array

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Sequence

    import numpy.typing as npt
    from zarr_indexing import ChunkPlan, GridPartition, LazyArray

    from zarr.core._gather import _Job, _Read
    from zarr.core.array import AsyncArray


__all__ = ["GatherRead", "gather", "gather_async"]


@dataclass(frozen=True, slots=True)
class GatherRead:
    """A lazy storage-grid plan and its writable NumPy destination.

    Inspect `plan.transform` without materializing the partition. The
    destination may be strided and require dtype conversion on assignment.
    """

    plan: ChunkPlan
    out: npt.NDArray[Any]

    @property
    def partition(self) -> GridPartition:
        """The storage-grid partition, computed on first access."""
        return self.plan.partition()


def _has_overlap(array: npt.NDArray[Any]) -> bool:
    """Check for overlapping elements within a writable view."""
    if array.flags.c_contiguous or array.flags.f_contiguous:
        return False
    # Strides are constant. Any overlapping pair can be shifted together
    # until one index is zero on an axis where the two indices differ.
    for axis, size in enumerate(array.shape):
        if size > 1:
            rows = array.swapaxes(0, axis)
            if np.shares_memory(rows[:1], rows[1:]):
                return True
    return False


def _check_disjoint(outs: Sequence[npt.NDArray[Any]]) -> None:
    """Only compare views whose byte ranges intersect, including strided views."""
    if len(outs) < 2:
        return
    bounds = sorted((*byte_bounds(out), i) for i, out in enumerate(outs) if out.size)
    for pos, (_, stop, i) in enumerate(bounds):
        for j in range(pos + 1, len(bounds)):
            start, _, other = bounds[j]
            if start >= stop:
                break
            if np.shares_memory(outs[i], outs[other]):
                raise ValueError(
                    f"destination {max(i, other)} overlaps destination {min(i, other)}"
                )


def gather(
    views: Sequence[LazyArray | AsyncLazyArray], *, out: Sequence[npt.NDArray[Any]] | None = None
) -> list[npt.NDArray[Any]]:
    """Read lazy views of zarr arrays together, one result per view.

    Views from `Array.lazy` and `AsyncArray.lazy` may be mixed.
    Views of the same array share storage chunk reads. Results follow input
    order, including repeated views. The built-in pipelines can share a
    shard fetch while decoding only the requested inner chunks.

    `out` gives a destination for each view, in the same order: a writable NumPy
    array of the view's shape, which can be a region of a larger one, such as one
    batch buffer shared by several arrays. Values are converted to its dtype as by
    assignment. Elements must not overlap within or between destinations.
    Without `out`, new arrays are returned. Views with a custom reader or executor must
    be materialized separately with `view.result()`.

    """
    return sync(gather_async(views, out=out))


async def gather_async(
    views: Sequence[LazyArray | AsyncLazyArray], *, out: Sequence[npt.NDArray[Any]] | None = None
) -> list[npt.NDArray[Any]]:
    """The asynchronous form of [`gather`][zarr.experimental.gather]."""
    LazyArray = _lazy_array_type()
    from zarr_indexing import BasicReader

    if isinstance(cast(object, views), LazyArray | AsyncLazyArray):
        raise TypeError("gather expects a sequence of views. For one view use gather([view]).")
    selections = tuple(v._view if isinstance(v, AsyncLazyArray) else v for v in views)
    sources: list[AsyncArray[Any]] = []
    for view in selections:
        if not isinstance(view, LazyArray):
            raise TypeError("gather expects a sequence of lazy views")
        array = _source_array(view.array)
        executor = view.plan_executor
        if type(view.reader) is not BasicReader or (
            executor is not None and executor is not _execute_plan
        ):
            raise TypeError(
                "gather does not support custom readers or executors. Use view.result() instead."
            )
        sources.append(array.async_array)

    if out is None:
        outs = [np.empty(view.shape, dtype=np.dtype(view.dtype)) for view in selections]
    else:
        outs = list(out)
        if len(outs) != len(selections):
            raise ValueError(f"out has {len(outs)} destinations for {len(selections)} views")
        for position, (view, destination) in enumerate(zip(selections, outs, strict=True)):
            if not isinstance(destination, np.ndarray):
                raise TypeError(
                    f"destination {position} is a {type(destination).__name__}, not a NumPy array"
                )
            if destination.shape != tuple(view.shape):
                raise ValueError(
                    f"destination {position} has shape {destination.shape}, not {tuple(view.shape)}"
                )
            if not destination.flags.writeable:
                raise ValueError(f"destination {position} is read-only")
            if _has_overlap(destination):
                raise ValueError(f"destination {position} has overlapping elements")
        _check_disjoint(outs)

    await _execute(zip(sources, selections, outs, strict=True), use_hooks=True)
    return outs


async def _read_custom(source: AsyncArray[Any], pairs: list[_Read], limit: int) -> None:
    from zarr_indexing import dimension_grids_from_chunks, plan_chunks

    grid = source._chunk_grid
    grids = dimension_grids_from_chunks(
        grid.chunk_shape if grid.is_regular else grid.chunk_sizes, source.shape
    )
    reads = [GatherRead(plan_chunks(view.transform, grids), dest) for view, dest in pairs]
    await source.codec_pipeline.read_gather(source, reads, concurrency=limit)


async def _execute(
    requests: Iterable[tuple[AsyncArray[Any], LazyArray | ChunkPlan, npt.NDArray[Any]]],
    *,
    limit: int | None = None,
    use_hooks: bool = False,
) -> None:
    arrays: dict[int, tuple[AsyncArray[Any], list[_Read]]] = {}
    for source, request, out in requests:
        if out.size:
            arrays.setdefault(id(source), (source, []))[1].append((request, out))

    if limit is None:
        limit = zarr_config.get("async.concurrency") or 1000
    if use_hooks and arrays:
        overrides = [
            key
            for key, (a, _) in arrays.items()
            if type(a.codec_pipeline).read_gather is not CodecPipeline.read_gather
        ]
        if overrides:
            share = max(1, limit // len(arrays))
            jobs: list[_Job] = [partial(_read_custom, *arrays.pop(key), share) for key in overrides]
            if arrays:
                # All default readers must share a single Fused worker cap.
                remaining = max(1, limit - len(overrides) * share)
                jobs.append(partial(_execute_default, arrays, remaining))
            await concurrent_foreach(((job,) for job in jobs), _run, min(limit, len(jobs)))
            return
    await _execute_default(arrays, limit)


async def _execute_default(
    arrays: dict[int, tuple[AsyncArray[Any], list[_Read]]], limit: int
) -> None:
    queues: list[Iterator[_Job | Iterator[_Job]]] = []
    fused: list[Iterator[_Job | Iterator[_Job]]] = []
    workers = limit
    single_source = len(arrays) == 1
    for source, reads in arrays.values():
        pipeline = source.codec_pipeline
        if type(pipeline) is FusedCodecPipeline:
            if not fused:
                workers = min(limit, _resolve_max_workers())
            fused.append(_chunk_jobs(pipeline, source, reads, workers, single_source=single_source))
        else:
            queues.append(_chunk_jobs(pipeline, source, reads, limit, single_source=single_source))

    pending: Iterator[_Job]
    if not queues:
        limit = workers
    if workers < limit:
        # Keep capacity for other pipelines while the Fused workers are busy.
        fused_jobs = _schedule(_interleave(fused))
        capped = (partial(_run, first, fused_jobs) for first in islice(fused_jobs, workers))
        pending = chain(capped, _schedule(_interleave(queues)))
    else:
        queues.extend(fused)
        pending = _schedule(_interleave(queues))
    # Avoid creating hundreds of idle tasks for a one-chunk selection.
    initial = list(islice(pending, limit))
    if initial:
        workers = len(initial)
        jobs = chain(initial, pending)
        del initial  # Release the first shard readers as soon as the pool consumes them.
        token = _in_chunk_worker.set(True)
        try:
            await concurrent_foreach(((job,) for job in jobs), _run, workers)
        finally:
            _in_chunk_worker.reset(token)


def _schedule(groups: Iterable[_Job | Iterator[_Job]]) -> Iterator[_Job]:
    """Start independent fetches first, then help finish the remaining shards."""
    active: dict[Iterator[_Job], None] = {}

    async def drain(first: _Job, group: Iterator[_Job]) -> None:
        await _run(first, group)
        del active[group]

    for group in groups:
        if callable(group):
            yield group
            continue
        active[group] = None
        yield partial(drain, next(group), group)
    # _interleave snapshots the active groups. All workers advance these
    # iterators synchronously on the same loop, so each job runs once.
    yield from _interleave(active)


async def _run(first: _Job, rest: Iterable[_Job] = ()) -> None:
    await first()
    for job in rest:
        await job()
