"""Read many lazy views of zarr arrays in one call."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from numpy.lib.array_utils import byte_bounds

from zarr.core.common import concurrent_foreach
from zarr.core.config import config as zarr_config
from zarr.core.sync import sync
from zarr.errors import LazyIndexingDisabledError
from zarr.experimental.lazy import AsyncLazyArray, _source_array

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy.typing as npt
    from zarr_indexing import ChunkPlan, GridPartition, LazyArray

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
    Without `out`, new arrays are returned. Views with a custom reader must
    be materialized separately with `view.result()`.

    Enable with `zarr.config.set({"experimental_lazy_indexing": True})`.
    """
    return sync(gather_async(views, out=out))


async def gather_async(
    views: Sequence[LazyArray | AsyncLazyArray], *, out: Sequence[npt.NDArray[Any]] | None = None
) -> list[npt.NDArray[Any]]:
    """The asynchronous form of [`gather`][zarr.experimental.gather.gather]."""
    if not zarr_config.get("experimental_lazy_indexing"):
        raise LazyIndexingDisabledError(
            "gather is experimental and disabled by default. Enable it with "
            "zarr.config.set({'experimental_lazy_indexing': True}) or "
            "ZARR_EXPERIMENTAL_LAZY_INDEXING=True"
        )
    from zarr_indexing import BasicReader, LazyArray

    if isinstance(cast(object, views), LazyArray | AsyncLazyArray):
        raise TypeError("gather expects a sequence of views. For one view use gather([view]).")
    selections = tuple(v._view if isinstance(v, AsyncLazyArray) else v for v in views)
    sources: list[AsyncArray[Any]] = []
    for view in selections:
        if not isinstance(view, LazyArray):
            raise TypeError("gather expects a sequence of lazy views")
        array = _source_array(view)
        if type(view.reader) is not BasicReader:
            raise TypeError("gather does not support custom readers. Use view.result() instead.")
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

    arrays: dict[int, tuple[AsyncArray[Any], list[tuple[LazyArray, npt.NDArray[Any]]]]] = {}
    for source, view, destination in zip(sources, selections, outs, strict=True):
        if destination.size:
            arrays.setdefault(id(source), (source, []))[1].append((view, destination))
    if not arrays:
        return outs

    # Split the configured budget between active sources, then between chunks.
    limit = zarr_config.get("async.concurrency") or 1000
    workers = min(limit, len(arrays))
    per_source = limit // workers

    async def read_source(
        source: AsyncArray[Any], pairs: list[tuple[LazyArray, npt.NDArray[Any]]]
    ) -> None:
        from zarr_indexing import dimension_grids_from_chunks, plan_chunks

        grid = source._chunk_grid
        grids = dimension_grids_from_chunks(
            grid.chunk_shape if grid.is_regular else grid.chunk_sizes, source.shape
        )
        reads = [GatherRead(plan_chunks(view.transform, grids), dest) for view, dest in pairs]
        await source.codec_pipeline.read_gather(source, reads, concurrency=per_source)

    await concurrent_foreach(arrays.values(), read_source, workers)
    return outs
