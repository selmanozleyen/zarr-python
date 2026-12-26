"""Tests for the experimental `Array.lazy` accessor."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

import hypothesis.extra.numpy as npst
import hypothesis.strategies as st
import numpy as np
import pytest
from hypothesis import given, settings
from numpy.testing import assert_array_equal

import zarr
from zarr.storage import MemoryStore
from zarr.testing.strategies import (
    orthogonal_indices,
    rectilinear_arrays,
    sharded_arrays,
    simple_arrays,
)

if TYPE_CHECKING:
    from collections.abc import Callable

    from zarr.types import AnyArray

pytest.importorskip("zarr_indexing", minversion="0.3.0")


pytestmark = pytest.mark.filterwarnings(
    "ignore::zarr.core.dtype.common.UnstableSpecificationWarning"
)

nonempty_shapes = npst.array_shapes(max_dims=4, min_side=1, max_side=10)
any_array = st.one_of(
    simple_arrays(shapes=nonempty_shapes),
    rectilinear_arrays(shapes=npst.array_shapes(max_dims=3, min_side=1, max_side=20)),
    sharded_arrays(shapes=npst.array_shapes(min_dims=1, max_dims=3, min_side=1, max_side=8)),
)
DATA = np.arange(17 * 13, dtype="int32").reshape(17, 13)


def make_array(*, shards: tuple[int, ...] | None = None, store: Any = None) -> AnyArray:
    arr = zarr.create_array(
        store if store is not None else {},
        shape=DATA.shape,
        chunks=(4, 4),
        shards=shards,
        dtype="int32",
    )
    arr[:] = DATA
    return arr


# The property tests use `zarray[...]` as the oracle, as tests/test_properties.py does:
# the strategies draw the NumPy data internally and do not return it.


@settings(deadline=None)
@given(data=st.data())
def test_basic_parity(data: st.DataObject) -> None:
    zarray = data.draw(any_array)
    nparray = zarray[...]
    # Negative steps included: lazy indexing supports them, eager zarr does not.
    sel = data.draw(npst.basic_indices(shape=nparray.shape))
    view = zarray.lazy[sel]
    expected = nparray[sel]
    assert view.shape == np.shape(expected)
    assert_array_equal(view.result(), expected)


@settings(deadline=None)
@given(data=st.data())
def test_oindex_parity(data: st.DataObject) -> None:
    zarray = data.draw(any_array)
    nparray = zarray[...]
    zsel, npsel = data.draw(orthogonal_indices(shape=nparray.shape))
    assert_array_equal(zarray.lazy.oindex[zsel].result(), nparray[npsel])


@settings(deadline=None)
@given(data=st.data())
def test_vindex_parity(data: st.DataObject) -> None:
    zarray = data.draw(any_array)
    nparray = zarray[...]
    sel = data.draw(npst.integer_array_indices(shape=nparray.shape))
    assert_array_equal(zarray.lazy.vindex[sel].result(), nparray[sel])


MASK = np.zeros(DATA.shape, dtype=bool)
MASK[::3, 1::4] = True


@pytest.mark.parametrize("shards", [None, (8, 8)])
@pytest.mark.parametrize(
    ("lazy", "expected"),
    [
        (lambda v: v.vindex[MASK], DATA[MASK]),
        (lambda v: v[2:15][1::2, 3:], DATA[2:15][1::2, 3:]),
        (lambda v: v[2:15][::-2, 5], DATA[2:15][::-2, 5]),
        (lambda v: v[1:][::2].oindex[[0, 3, 3], [1, 0]], DATA[1:][::2][np.ix_([0, 3, 3], [1, 0])]),
    ],
    ids=["mask", "compose", "reverse", "compose-oindex"],
)
def test_selection(
    shards: tuple[int, ...] | None, lazy: Callable[[Any], Any], expected: np.ndarray[Any, Any]
) -> None:
    assert_array_equal(lazy(make_array(shards=shards).lazy).result(), expected)


def test_points_with_broadcast_axis() -> None:
    a = make_array()
    points = ([0, 3, 4], [5, 4, 0])
    view = a.lazy.vindex[points][:, None].oindex[:, [0, 0]]
    assert_array_equal(view.result(), DATA[points][:, None][:, [0, 0]])


@pytest.mark.parametrize("pipeline", ["Batched", "Fused"])
@pytest.mark.parametrize("shards", [None, (8, 8)])
def test_single_eager_request(
    monkeypatch: pytest.MonkeyPatch, pipeline: str, shards: tuple[int, ...] | None
) -> None:
    with zarr.config.set(
        {"codec_pipeline.path": f"zarr.core.codec_pipeline.{pipeline}CodecPipeline"}
    ):
        a = make_array(shards=shards)
    codec = a.async_array.codec_pipeline
    read = type(codec).read
    requests = []

    async def record(self: Any, batch: Any, *args: Any, **kwargs: Any) -> Any:
        if self is codec:
            requests.append([str(item[0]) for item in batch])
        return await read(self, batch, *args, **kwargs)

    monkeypatch.setattr(type(codec), "read", record)
    view = a.lazy[1:16][1::2, 1:11]
    assert view.shape == (7, 10)
    assert view.dtype == a.dtype
    assert requests == []
    assert_array_equal(np.asarray(view), DATA[2:16:2, 1:11])
    assert len(requests) == 1
    assert_array_equal(a[2:16:2, 1:11], DATA[2:16:2, 1:11])
    assert len(requests) == 2
    assert requests[0] == requests[1]


async def test_async_result(monkeypatch: pytest.MonkeyPatch) -> None:
    loop = asyncio.get_running_loop()
    a = make_array(store=MemoryStore()).async_array
    get = a.store.get
    calls = []

    async def record(*args: Any, **kwargs: Any) -> Any:
        calls.append(asyncio.get_running_loop())
        return await get(*args, **kwargs)

    monkeypatch.setattr(a.store, "get", record)
    view = a.lazy[2:15][::-2, 5]
    with pytest.raises(TypeError, match="await"):
        np.asarray(view)
    assert not calls
    assert_array_equal(await view.result(), DATA[2:15][::-2, 5])
    assert set(calls) == {loop}


def test_deferred_read() -> None:
    a = make_array()
    view = a.lazy[2, 1]
    with pytest.raises(TypeError, match="Materialize"):
        a.lazy[view]
    a[2, 1] = -1
    value = view.result()
    assert value.shape == ()
    assert value.dtype == DATA.dtype
    assert value == -1


def test_indexing_array_keys_do_not_trigger_reads() -> None:
    from zarr_indexing import EagerArrayAdapter, LazyArray

    from zarr.storage import LoggingStore

    store = LoggingStore(store=MemoryStore())
    a = make_array(store=store)

    class ArrayKey:
        def __array__(self, *args: Any, **kwargs: Any) -> Any:
            pytest.fail("array key was materialized")

    scalar = LazyArray(a)[0, 0]
    store.counter.clear()
    for key in (scalar, slice(scalar), [scalar], [EagerArrayAdapter(scalar)], [ArrayKey()]):
        with pytest.raises(TypeError, match="Materialize"):
            a.lazy.oindex[key]
    assert not store.counter["get"]
    assert not store.counter["get_sync"]


def test_large_grid() -> None:
    a = zarr.create_array({}, shape=(2**40,), chunks=(1,), dtype="i4")
    assert a.lazy[:0].result().shape == (0,)
    assert a.lazy[-1].result() == 0


def test_missing_chunk_policy() -> None:
    a = zarr.create_array(
        {}, shape=(8,), chunks=(4,), dtype="i4", config={"read_missing_chunks": False}
    )
    a[:4] = np.arange(4)
    view = a.lazy[:]
    assert_array_equal(view[:4].result(), np.arange(4))
    with pytest.raises(zarr.errors.ChunkNotFoundError):
        view.result()


def test_resized_source() -> None:
    a = zarr.create_array({}, shape=(12,), dtype="i4")
    view = a.lazy[1:]
    a.resize((7,))
    for stale in (view, view[1:], view[:0]):
        with pytest.raises(ValueError, match="resized"):
            stale.result()
    assert a.lazy[:].result().shape == (7,)


def test_lazy_stride_does_not_extend_chunk_scan() -> None:
    a = zarr.create_array({}, shape=(2**20,), chunks=(1,), dtype="u1")
    view = a.lazy[: 1 : 2**20]
    indexer, _, _ = view._indexer()
    from zarr.core.indexing import BasicIndexer, SliceDimIndexer

    assert isinstance(indexer, BasicIndexer)
    axis = indexer.dim_indexers[0]
    assert isinstance(axis, SliceDimIndexer)
    assert axis.stop == 1
    assert_array_equal(view.result(), [0])


def test_lazy_large_composed_stride() -> None:
    a = zarr.create_array({}, data=np.arange(4), chunks=(2,))
    view = a.lazy[:: 2**32][:: 2**32]
    assert_array_equal(view.oindex[[0, 0]].result(), [0, 0])


def test_lazy_coordinates_with_large_stride() -> None:
    step = 2**53
    a = zarr.create_array({}, shape=(step + 1, 2, 2), chunks=(1, 2, 2), dtype="i4")
    a[step] = 1
    view = a.lazy[::step].vindex[..., [0, 1], [1, 0]]
    assert_array_equal(view.result(), [[0, 0], [1, 1]])
    single = a.lazy[::step][::step].vindex[..., [0, 1], [1, 0]]
    assert_array_equal(single.result(), [[0, 0]])
