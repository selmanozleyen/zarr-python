"""Async execution of lazy Zarr selections."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from zarr.experimental.gather import gather_async

if TYPE_CHECKING:
    import numpy.typing as npt
    from zarr_indexing import LazyArray


async def result_async(view: LazyArray) -> npt.NDArray[Any]:
    """Materialize one lazy Zarr view with the default reader on the calling event loop."""
    (result,) = await gather_async([view])
    return result
