"""Lazy Zarr views that read on the calling event loop."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from zarr.core.array import Array
from zarr.core.common import concurrent_foreach
from zarr.core.config import config
from zarr.errors import LazyIndexingDisabledError

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from typing import Never

    import numpy.typing as npt
    from zarr_indexing import IndexTransform, LazyArray, Partition

    from zarr.types import AnyArray


@dataclass(frozen=True, slots=True)
class _ChunkedSource:
    """Expose compact storage chunks to zarr-indexing 0.3's public constructor."""

    array: AnyArray
    chunks: tuple[int, ...] | tuple[tuple[int, ...], ...]

    @property
    def shape(self) -> tuple[int, ...]:
        return self.array.shape

    @property
    def dtype(self) -> np.dtype[Any]:
        return self.array.dtype

    def __getitem__(self, key: Any) -> Any:
        return self.array[key]

    def __setitem__(self, key: Any, value: Any) -> None:
        self.array[key] = value


def _source_array(view: LazyArray) -> AnyArray:
    source = view.array
    if isinstance(source, _ChunkedSource):
        return source.array
    if not isinstance(source, Array):
        raise TypeError("Expected a lazy view of a Zarr array")
    return source


@dataclass(frozen=True, slots=True)
class _AsyncIndexer:
    select: Callable[[Any], LazyArray]

    def __getitem__(self, key: Any) -> AsyncLazyArray:
        return AsyncLazyArray(self.select(key))


@dataclass(frozen=True, slots=True, eq=False)
class AsyncLazyArray:
    """Read-only view from `AsyncArray.lazy`. Only `result()` needs an await."""

    _view: LazyArray

    @property
    def shape(self) -> tuple[int, ...]:
        return self._view.shape

    @property
    def ndim(self) -> int:
        return self._view.ndim

    @property
    def size(self) -> int:
        return self._view.size

    @property
    def dtype(self) -> np.dtype[Any]:
        return _source_array(self._view).dtype

    @property
    def transform(self) -> IndexTransform:
        return self._view.transform

    @property
    def dim_names(self) -> tuple[str | None, ...] | None:
        return getattr(self._view, "dim_names", None)

    def select_by_name(self, region: Mapping[str, int | slice | npt.ArrayLike]) -> AsyncLazyArray:
        """Select by dimension name when supported by zarr-indexing."""
        if not hasattr(self._view, "select_by_name"):
            raise NotImplementedError("This version of zarr-indexing lacks dimension labels")
        return AsyncLazyArray(self._view.select_by_name(region))

    def __getitem__(self, key: Any) -> AsyncLazyArray:
        return AsyncLazyArray(self._view[key])

    @property
    def oindex(self) -> _AsyncIndexer:
        """Compose an orthogonal selection without reading."""
        return _AsyncIndexer(self._view.oindex.__getitem__)

    @property
    def vindex(self) -> _AsyncIndexer:
        """Compose a coordinate or mask selection without reading."""
        return _AsyncIndexer(self._view.vindex.__getitem__)

    def __bool__(self) -> Never:
        raise TypeError("Use 'await view.result()' before testing an async view's truth value")

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> Never:
        raise TypeError("Use 'await view.result()' before converting an async view to NumPy")

    async def result(self) -> npt.NDArray[Any]:
        """Read this selection on the calling event loop."""
        if not config.get("experimental_lazy_indexing"):
            raise LazyIndexingDisabledError("Enable experimental_lazy_indexing to read lazy views.")
        from zarr_indexing import BasicReader, ReadContext, numpy_reader

        view = self._view
        if type(view.reader) is not BasicReader:
            raise TypeError("Async reads require the default reader")
        source = _source_array(view).async_array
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
