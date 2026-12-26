"""Experimental, read-only views. Compose with zarr-indexing and read once with Zarr."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cache
from math import prod
from typing import TYPE_CHECKING, Any, Literal, Self

import numpy as np
from packaging.version import Version

from zarr.core.array import Array, AsyncArray
from zarr.core.buffer import default_buffer_prototype
from zarr.core.indexing import (
    BasicIndexer,
    CoordinateIndexer,
    OrthogonalIndexer,
    _IntervalDimIndexer,
)
from zarr.core.sync import sync

if TYPE_CHECKING:
    import numpy.typing as npt
    from zarr_indexing import IndexTransform
    from zarr_indexing.boundary import SelectionMode

    from zarr.core.indexing import Indexer


_MIN_INDEXING_VERSION = Version("0.3.0")
_INSTALL_HINT = f"Install zarr-indexing>={_MIN_INDEXING_VERSION} to use .lazy"


@cache
def _check_indexing_version(installed: str) -> None:
    # Earlier releases can silently wrap out-of-bounds unsigned indices.
    if Version(installed) < _MIN_INDEXING_VERSION:
        raise AttributeError(f"{_INSTALL_HINT} (found {installed})")


def _check_key(key: Any, array_types: tuple[type, ...]) -> None:
    """Reject implicit array reads during index normalization."""
    if isinstance(key, (np.ndarray, np.generic)):
        return
    if isinstance(key, array_types) or hasattr(type(key), "__array__"):
        raise TypeError("Materialize array indices before indexing a lazy view")
    if isinstance(key, slice):
        key = (key.start, key.stop, key.step)
    if isinstance(key, (tuple, list)):
        for item in key:
            _check_key(item, array_types)


@dataclass(frozen=True, slots=True)
class _Indexer[V: _View]:
    view: V
    mode: Literal["orthogonal", "vectorized"]

    def __getitem__(self, key: Any) -> V:
        return self.view._select(key, self.mode)


@dataclass(frozen=True, slots=True, eq=False)
class _View:
    _source: AsyncArray[Any]
    transform: IndexTransform
    _source_shape: tuple[int, ...]

    @classmethod
    def _from_array(cls, source: Array[Any] | AsyncArray[Any]) -> Self:
        try:
            import zarr_indexing.boundary
        except ModuleNotFoundError as e:
            if e.name not in {"zarr_indexing", "zarr_indexing.boundary"}:
                raise
            raise AttributeError(_INSTALL_HINT) from e
        _check_indexing_version(zarr_indexing.__version__)
        if type(source) is Array:
            source = source.async_array
        if type(source) is not AsyncArray:
            raise TypeError("Array subclasses must provide their own lazy accessor")
        return cls(source, zarr_indexing.IndexTransform.from_shape(source.shape), source.shape)

    @property
    def shape(self) -> tuple[int, ...]:
        return self.transform.domain.shape

    @property
    def ndim(self) -> int:
        return len(self.shape)

    @property
    def size(self) -> int:
        return prod(self.shape)

    @property
    def dtype(self) -> np.dtype[Any]:
        return self._source.dtype

    def _select(self, key: Any, mode: SelectionMode) -> Self:
        from zarr_indexing import LazyArray as IndexingArray
        from zarr_indexing import boundary

        _check_key(key, (_View, Array, AsyncArray, IndexingArray))
        if hasattr(boundary, "select_positional"):
            selected = boundary.select_positional(self.transform, key, mode)
        else:
            # zarr-indexing 0.3 predates select_positional and Intervals.
            transform = self.transform
            if mode != "basic":
                scalars, key = boundary.split_scalar_axes(key, transform.domain, mode)
                if scalars is not None:
                    transform = transform[scalars]
            literal = boundary.normalize_positional_selection(key, transform.domain, mode)
            selected = transform[literal] if mode == "basic" else transform.select(literal, mode)
        return type(self)(self._source, selected, self._source_shape)

    def __getitem__(self, key: Any) -> Self:
        return self._select(key, "basic")

    @property
    def oindex(self) -> _Indexer[Self]:
        return _Indexer(self, "orthogonal")

    @property
    def vindex(self) -> _Indexer[Self]:
        return _Indexer(self, "vectorized")

    def __bool__(self) -> bool:
        raise TypeError("Materialize a lazy view before testing its truth value")

    def _indexer(self) -> tuple[Indexer, list[int], list[int]]:
        """Translate one composed transform into a native eager request.

        Constants drop axes, orthogonal maps retain them, and correlated
        maps use coordinate indexing. Read reversed slices in ascending order.
        """
        from zarr_indexing import ConstantMap, DimensionMap

        domain = self.transform.domain
        mode = self.transform.index_array_structure
        key: list[Any] = []
        axes: list[int] = []
        reverse = []
        for m in self.transform.output:
            if isinstance(m, ConstantMap):
                key.append(m.offset)
            elif isinstance(m, DimensionMap):
                axis = m.input_dimension
                start = m.offset + m.stride * domain.inclusive_min[axis]
                step = m.stride
                if step < 0:
                    start += (self.shape[axis] - 1) * step
                    step = -step
                    reverse.append(axis)
                # Do not scan unselected chunks after the last strided point.
                stop = start + step * (self.shape[axis] - 1) + 1
                if mode == "general":
                    # CoordinateIndexer broadcasts these axes with the point arrays.
                    shape = [1] * self.ndim
                    shape[axis] = -1
                    # arange(start, stop, step) can round down the count for large strides.
                    coords = np.arange(self.shape[axis], dtype=np.intp)
                    if coords.size > 1:  # A singleton's stride may exceed intp.
                        coords *= step
                    coords += start
                    key.append(coords.reshape(shape))
                else:
                    axes.append(axis)
                    key.append(slice(start, stop, step))
            elif mode == "orthogonal" and m.stride == 1 and hasattr(m, "intervals"):
                from zarr_indexing.boundary import normalize_intervals

                axes.append(m.dependency_axes[0])
                grid = self._source._chunk_grid._dimensions[len(key)]
                interval = normalize_intervals(m, grid.extent)
                key.append(
                    interval if isinstance(interval, slice) else _IntervalDimIndexer(interval, grid)
                )
            else:
                values = m.index_array
                if m.offset or m.stride != 1:
                    try:
                        values = m.offset + m.stride * values
                    except OverflowError:
                        # Composing strides can exceed intp even for a single point.
                        values = np.asarray(
                            m.offset + m.stride * values.astype(object), dtype=np.intp
                        )
                if mode == "orthogonal":
                    axes.append(m.dependency_axes[0])
                    values = values.reshape(-1)
                key.append(values)

        shape_and_grid = self._source.shape, self._source._chunk_grid
        indexer: Indexer
        if mode == "general":
            indexer = CoordinateIndexer(tuple(key), *shape_and_grid)
        elif mode == "orthogonal":
            indexer = OrthogonalIndexer(tuple(key), *shape_and_grid, for_read=True)
        else:
            indexer = BasicIndexer(tuple(key), *shape_and_grid)
        return indexer, axes, reverse

    def _check_shape(self) -> None:
        if self._source.shape != self._source_shape:
            raise ValueError("Source array was resized. Create a new lazy view.")

    async def _read(self) -> npt.NDArray[Any]:
        self._check_shape()
        if not self.size:
            return np.empty(self.shape, dtype=self.dtype)
        indexer, axes, reverse = self._indexer()
        # Keep the buffer even for a scalar so NumPy retains its exact dtype.
        prototype = default_buffer_prototype()
        out = prototype.nd_buffer.empty(
            shape=indexer.shape, dtype=self.dtype, order=self._source.order
        )
        await self._source._get_selection(indexer, prototype=prototype, out=out)

        values = out.as_numpy_array()
        if axes != sorted(axes):
            values = values.transpose(np.argsort(axes))
        if values.shape != self.shape:
            # Scalar maps may represent retained singleton or broadcast axes.
            if values.size != self.size:
                shape = (
                    indexer.sel_shape
                    if isinstance(indexer, CoordinateIndexer)
                    else tuple(n if i in axes else 1 for i, n in enumerate(self.shape))
                )
                values = np.broadcast_to(values.reshape(shape), self.shape).copy()
            else:
                values = values.reshape(self.shape)
        return np.flip(values, axis=tuple(reverse)) if reverse else values


class LazyArray(_View):
    """Deferred selection created by `Array.lazy`. Direct construction is unsupported."""

    def result(self) -> npt.NDArray[Any]:
        """Read the selected values into a NumPy array."""
        return sync(self._read())

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> npt.NDArray[Any]:
        if copy is False:
            raise ValueError("Materializing a lazy view requires a copy")
        return np.asarray(self.result(), dtype=dtype)


class AsyncLazyArray(_View):
    """Deferred selection created by `AsyncArray.lazy`. Direct construction is unsupported."""

    async def result(self) -> npt.NDArray[Any]:
        """Read the selected values on the calling event loop."""
        return await self._read()

    def __array__(self, dtype: Any = None, copy: bool | None = None) -> npt.NDArray[Any]:
        raise TypeError("Use 'await view.result()' to materialize an async view")
