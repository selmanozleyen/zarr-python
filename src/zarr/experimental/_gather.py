"""Read many lazy views of zarr arrays in one call."""

from __future__ import annotations

import os
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from numpy.lib.array_utils import byte_bounds

from zarr.core._gather import _read_views
from zarr.core.sync import sync
from zarr.experimental.lazy import AsyncLazyArray, _lazy_array_type, _read_plan_into, _source_array

if TYPE_CHECKING:
    import numpy.typing as npt
    from zarr_indexing import LazyArray

    from zarr.core.array import AsyncArray


__all__ = ["gather", "gather_async"]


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
    # Always check virtual addresses. Two independent maps can also alias
    # the same file offsets despite having unrelated virtual addresses.
    bounds = [(*byte_bounds(out), i, 0) for i, out in enumerate(outs) if out.size]
    files: dict[tuple[int, int], list[tuple[int, int, int, int]]] = {}
    for start, stop, i, _ in bounds:
        root = outs[i]
        while True:
            base: object = root.base
            if isinstance(base, memoryview):
                base = base.obj
            if not isinstance(base, np.ndarray):
                break
            root = base
        if isinstance(root, np.memmap) and root.filename is not None:
            try:
                info = os.stat(root.filename)
            except OSError:
                continue  # An open mapping can outlive its directory entry.
            shift = root.offset - root.ctypes.data
            files.setdefault((info.st_dev, info.st_ino), []).append(
                (start + shift, stop + shift, i, shift)
            )

    for spans in (bounds, *files.values()):
        spans.sort()
        for pos, (_, stop, i, shift) in enumerate(spans):
            for j in range(pos + 1, len(spans)):
                start, _, other, other_shift = spans[j]
                if start >= stop:
                    break
                # NumPy can resolve interleaved strides within one mapping.
                if shift != other_shift or np.shares_memory(outs[i], outs[other]):
                    raise ValueError(
                        f"destination {max(i, other)} overlaps destination {min(i, other)}"
                    )


def gather(
    views: Sequence[LazyArray | AsyncLazyArray], *, out: Sequence[npt.NDArray[Any]] | None = None
) -> list[npt.NDArray[Any]]:
    """Read lazy views of zarr arrays together, one result per view.

    Views from `Array.lazy` and `AsyncArray.lazy` may be mixed.
    Views of the same array share storage chunk reads. Results follow input
    order, including repeated views. Arrays share a single chunk worker limit.
    The built-in pipelines can share a
    shard fetch while decoding only the requested inner chunks.

    `out` gives a destination for each view, in the same order: a writable NumPy
    array of the view's shape, which can be a region of a larger one, such as one
    batch buffer shared by several arrays. Values are converted to its dtype as by
    assignment. Elements must not overlap within or between destinations.
    Separate mappings of one file must have disjoint byte ranges.
    Without `out`, new arrays are returned. Views with a custom reader must
    be materialized separately with `view.result()`.

    """
    return sync(gather_async(views, out=out))


async def gather_async(
    views: Sequence[LazyArray | AsyncLazyArray], *, out: Sequence[npt.NDArray[Any]] | None = None
) -> list[npt.NDArray[Any]]:
    """The asynchronous form of [`gather`][zarr.experimental.gather]."""
    LazyArray = _lazy_array_type(ImportError)
    from zarr_indexing import BasicReader, PlanReader

    if not isinstance(cast(object, views), Sequence):
        raise TypeError("gather expects a sequence of views. For one view use gather([view]).")
    selections = tuple(v._view if isinstance(v, AsyncLazyArray) else v for v in views)
    sources: list[AsyncArray[Any]] = []
    for view in selections:
        if not isinstance(view, LazyArray):
            raise TypeError("gather expects a sequence of lazy views")
        array = _source_array(view.array)
        reader = view.reader
        if type(reader) is not BasicReader and not (
            type(reader) is PlanReader
            and reader.read_plan_into is _read_plan_into
            and type(reader.part_reader) is BasicReader
        ):
            raise TypeError("gather does not support custom readers. Use view.result() instead.")
        sources.append(array.async_array)

    if out is None:
        outs = [np.empty(view.shape, dtype=np.dtype(view.dtype)) for view in selections]
    else:
        if not isinstance(cast(object, out), Sequence):
            raise TypeError("out must be a sequence of NumPy arrays")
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

    await _read_views(zip(sources, selections, outs, strict=True))
    return outs
