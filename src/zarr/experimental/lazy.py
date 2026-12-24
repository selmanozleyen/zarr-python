"""Lazy Zarr views that read on the calling event loop."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np

from zarr.core.array import Array
from zarr.core.sync import sync

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from typing import Never

    import numpy.typing as npt
    from zarr_indexing import ChunkPlan, IndexTransform, LazyArray

    from zarr.types import AnyArray


def _lazy_array_type(error: type[Exception] = AttributeError) -> type[LazyArray]:
    """Check the optional dependency at each public entry point."""
    try:
        import zarr_indexing
    except ModuleNotFoundError as e:
        if e.name != "zarr_indexing":
            raise
        raise error("Install zarr-indexing to use .lazy") from e
    if (
        not hasattr(zarr_indexing, "LazyArray")
        or not hasattr(zarr_indexing.LazyArray, "from_zarr")
        or not hasattr(zarr_indexing.LazyArray, "with_plan_executor")
        or not hasattr(zarr_indexing.lazy_array, "PartGrid")
    ):
        raise error("Upgrade zarr-indexing to a release with compact grids and plan executors")
    return zarr_indexing.LazyArray


def _source_array(source: object) -> AnyArray:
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
        return _source_array(self._view.array).dtype

    @property
    def transform(self) -> IndexTransform:
        return self._view.transform

    @property
    def dim_names(self) -> tuple[str | None, ...] | None:
        return self._view.dim_names

    def select_by_name(self, region: Mapping[str, int | slice | npt.ArrayLike]) -> AsyncLazyArray:
        """Select by dimension name."""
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
        from zarr.experimental._gather import _execute

        out = np.empty(self.shape, dtype=self.dtype)
        await _execute(_source_array(self._view.array).async_array, self._view, out)
        return out


def _execute_plan(source: object, plan: ChunkPlan, out: npt.NDArray[Any]) -> None:
    """Run one synchronous result through the lazy scheduler."""
    from zarr.experimental._gather import _execute

    sync(_execute(_source_array(source).async_array, plan, out))
