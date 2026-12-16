"""Async execution of lazy Zarr selections."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from zarr.core.array import Array
from zarr.core.common import concurrent_foreach
from zarr.core.config import config
from zarr.errors import LazyIndexingDisabledError

if TYPE_CHECKING:
    import numpy.typing as npt
    from zarr_indexing import LazyArray, Partition


async def result_async(view: LazyArray) -> npt.NDArray[Any]:
    """Materialize one lazy Zarr view with the default reader on the calling event loop."""
    if not config.get("experimental_lazy_indexing"):
        raise LazyIndexingDisabledError("Enable experimental_lazy_indexing to read lazy views.")
    from zarr_indexing import BasicReader, LazyArray, ReadContext, numpy_reader

    if not isinstance(view, LazyArray):
        raise TypeError("result_async expects a lazy view")
    if not isinstance(view.array, Array):
        raise TypeError("result_async expects a lazy view of a Zarr array")
    if type(view.reader) is not BasicReader:
        raise TypeError("Custom readers must use view.result()")

    source = view.array.async_array
    out = np.empty(view.shape, dtype=view.dtype)

    async def read(part: Partition) -> None:
        box = part.view.bounding_box()
        if box is None:
            return
        block = await source.getitem(tuple(slice(lo, hi) for lo, hi in box))
        transform = part.view.transform.translate(tuple(-lo for lo, _ in box))
        values = np.empty(part.view.shape, dtype=out.dtype)
        numpy_reader.read_into(np.asarray(block), ReadContext(transform), values)
        out[(*part.out_selection, ...)] = values

    await concurrent_foreach(
        ((part,) for part in view.parts()), read, config.get("async.concurrency") or 1000
    )
    return out
