"""Read many lazy views of zarr arrays in one call."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from zarr.core.buffer import default_buffer_prototype
from zarr.core.sync import sync
from zarr.experimental.lazy import AsyncLazyArray, LazyArray

if TYPE_CHECKING:
    import numpy.typing as npt


__all__ = ["gather", "gather_async"]


def gather(views: Sequence[LazyArray | AsyncLazyArray]) -> list[npt.NDArray[Any]]:
    """Read lazy views of zarr arrays together, one result per view.

    Mix views from `Array.lazy` and `AsyncArray.lazy` in any order.
    Results follow input order, including repeated views. Each view is
    materialized through its array's existing codec pipeline. This
    function runs on Zarr's background event loop. For stores bound
    to the calling event loop, use `await gather_async(views)`.
    """
    return sync(gather_async(views))


async def gather_async(views: Sequence[LazyArray | AsyncLazyArray]) -> list[npt.NDArray[Any]]:
    """The asynchronous form of [`gather`][zarr.experimental.gather]."""
    if not isinstance(cast(object, views), Sequence):
        raise TypeError("gather expects a sequence of views. For one view use gather([view]).")
    selections = tuple(views)
    if not all(isinstance(v, (LazyArray, AsyncLazyArray)) for v in selections):
        raise TypeError("gather expects a sequence of lazy views")

    results: list[npt.NDArray[Any]] = [np.empty(0)] * len(selections)
    groups: dict[int, list[int]] = {}
    for i, view in enumerate(selections):
        view._check_shape()
        if view.size:
            groups.setdefault(id(view._source), []).append(i)
        else:
            results[i] = np.empty(view.shape, dtype=view.dtype)

    # Each array's pipeline already schedules concurrent chunk reads.
    for indices in groups.values():
        views_for_array = [selections[i] for i in indices]
        for i, result in zip(indices, await _read_array(views_for_array), strict=True):
            results[i] = result
    return results


async def _read_array(views: list[LazyArray | AsyncLazyArray]) -> list[npt.NDArray[Any]]:
    if len(views) == 1:
        return [await views[0]._read()]
    # A previous array's I/O may have yielded since preflight. All views
    # here shared one source shape at validation time.
    views[0]._check_shape()
    source = views[0]._source
    prototype = default_buffer_prototype()
    plans = [v._indexer() for v in views]
    buffers = [
        prototype.nd_buffer.empty(shape=indexer.shape, dtype=source.dtype, order=source.order)
        for indexer, _, _ in plans
    ]
    await source._get_selections(
        [(plan[0], buf) for plan, buf in zip(plans, buffers, strict=True)],
        prototype=prototype,
    )
    return [v._result(*plan, buf) for v, plan, buf in zip(views, plans, buffers, strict=True)]
