"""Lazy Zarr views that read on the calling event loop."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from typing import TYPE_CHECKING, Any

from zarr.core.array import Array, AsyncArray, _is_native_array
from zarr.core.sync import sync

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping
    from typing import Never

    import numpy as np
    import numpy.typing as npt
    from zarr_indexing import ChunkPlan, IndexTransform, LazyArray, PlanReader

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
        or not hasattr(getattr(zarr_indexing, "PlanReader", None), "part_reader")
        or not hasattr(zarr_indexing.lazy_array, "PartGrid")
    ):
        raise error("Upgrade zarr-indexing to a release with compact grids and PlanReader")
    return zarr_indexing.LazyArray


def _source_array(source: object) -> AnyArray:
    if not _is_native_array(source):
        raise TypeError("Expected a plain Zarr array. For subclasses use view.result().")
    return source


def _check_key(key: Any) -> None:
    """Avoid implicit synchronous reads through __index__ or __array__."""
    from zarr_indexing import LazyArray

    def check(value: Any) -> None:
        if isinstance(value, (LazyArray, AsyncLazyArray, Array, AsyncArray)):
            raise TypeError("Materialize lazy indices before indexing an async view")
        if isinstance(value, slice):
            value = (value.start, value.stop, value.step)
        if isinstance(value, (tuple, list)):
            for item in value:
                check(item)

    check(key)


@dataclass(frozen=True, slots=True)
class _AsyncIndexer:
    select: Callable[[Any], LazyArray]

    def __getitem__(self, key: Any) -> AsyncLazyArray:
        _check_key(key)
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
        _check_key(tuple(region.values()))
        return AsyncLazyArray(self._view.select_by_name(region))

    def __getitem__(self, key: Any) -> AsyncLazyArray:
        _check_key(key)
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
        import numpy as np

        from zarr.core._gather import _read_view

        array = _source_array(self._view.array).async_array
        out = np.empty(self.shape, dtype=self.dtype)
        await _read_view(array, self._view, out)
        return out


@cache
def _zarr_reader() -> PlanReader:
    from zarr_indexing import PlanReader

    return PlanReader(_read_plan_into)


def _read_plan_into(source: object, plan: ChunkPlan, out: npt.NDArray[Any]) -> None:
    """Run a single plan directly on its source pipeline."""
    from zarr.core._gather import _read_view

    array = _source_array(source).async_array
    sync(_read_view(array, plan, out))
