"""Tests for the experimental `Array.lazy` accessor."""

from __future__ import annotations

import asyncio
import sys
from typing import TYPE_CHECKING, Any

import hypothesis.extra.numpy as npst
import hypothesis.strategies as st
import numpy as np
import pytest
from hypothesis import given, settings
from numpy.testing import assert_array_equal

import zarr
from zarr.errors import LazyIndexingDisabledError
from zarr.experimental import AsyncLazyArray
from zarr.storage import LoggingStore, MemoryStore
from zarr.testing.strategies import (
    orthogonal_indices,
    rectilinear_arrays,
    sharded_arrays,
    simple_arrays,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from zarr.types import AnyArray

pytest.importorskip("zarr_indexing")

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


@pytest.fixture(autouse=True)
def lazy_enabled() -> Iterator[None]:
    with zarr.config.set({"experimental_lazy_indexing": True}):
        yield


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


def test_no_io_before_result() -> None:
    store = LoggingStore(store=MemoryStore())
    arr = make_array(store=store)
    store.counter.clear()
    view = arr.lazy[1:15, ::2].oindex[[0, 2, 2], :][1:]
    view = view.vindex[[0, 1], [1, 2]]
    assert view.shape == (2,)
    assert dict(store.counter) == {}
    assert_array_equal(np.asarray(view), DATA[1:15, ::2][[2, 2]][[0, 1], [1, 2]])
    assert store.counter["get"] > 0


def test_write() -> None:
    arr = make_array()
    arr.lazy[2:4, ::5] = -1
    expected = DATA.copy()
    expected[2:4, ::5] = -1
    assert_array_equal(arr[...], expected)


async def test_async_array_lazy() -> None:
    a = make_array()
    # The source determines the contract even inside an active event loop.
    sync_view = a.lazy[3:7, 1]
    view = a.async_array.lazy[3:7, 1]
    assert isinstance(view, AsyncLazyArray)
    assert (view.shape, view.ndim, view.size, view.dtype) == ((4,), 1, 4, DATA.dtype)
    assert view.transform.domain.shape == view.shape
    assert_array_equal(await view.result(), sync_view.result())
    assert_array_equal(await view[::-1].result(), DATA[3:7, 1][::-1])


def test_async_view_no_implicit_io() -> None:
    store = LoggingStore(store=MemoryStore())
    view = make_array(store=store).async_array.lazy[:4]
    store.counter.clear()
    with pytest.raises(TypeError, match="await view.result"):
        np.asarray(view)
    with pytest.raises(TypeError, match="await view.result"):
        bool(view)
    with pytest.raises(TypeError):
        view[0] = 0  # type: ignore[index]
    assert dict(store.counter) == {}


def test_flag_off_raises() -> None:
    arr = make_array()
    with zarr.config.set({"experimental_lazy_indexing": False}):
        for source in (arr, arr.async_array):
            assert not hasattr(source, "lazy")
            with pytest.raises(LazyIndexingDisabledError, match="ZARR_EXPERIMENTAL_LAZY_INDEXING"):
                _ = source.lazy


def test_flag_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ZARR_EXPERIMENTAL_LAZY_INDEXING", "True")
    zarr.config.reset()
    assert zarr.config.get("experimental_lazy_indexing") is True
    assert_array_equal(make_array().lazy[2:4, 1].result(), DATA[2:4, 1])


def test_zarr_indexing_missing(monkeypatch: pytest.MonkeyPatch) -> None:
    arr = make_array()
    monkeypatch.setitem(sys.modules, "zarr_indexing", None)
    with pytest.raises(ImportError, match=r"zarr\[lazy\]"):
        _ = arr.lazy


def test_full_shard_read() -> None:
    store = LoggingStore(store=MemoryStore())
    arr = make_array(shards=(8, 8), store=store)
    store.counter.clear()
    assert_array_equal(arr.lazy[:8, :8].result(), DATA[:8, :8])
    assert store.counter["get"] == 1


async def test_lazy_dimension_names() -> None:
    a = zarr.create_array({}, data=DATA, chunks=(4, 4), dimension_names=("row", "feature"))
    view = a.lazy
    async_view = a.async_array.lazy
    assert view.dim_names == async_view.dim_names == ("row", "feature")
    key = {"row": slice(1, 3)}
    assert_array_equal(view.select_by_name(key).result(), DATA[1:3])
    assert_array_equal(await async_view.select_by_name(key).result(), DATA[1:3])


@pytest.mark.parametrize("shards", [None, (8, 8)])
async def test_lazy_regular_grid(
    monkeypatch: pytest.MonkeyPatch, shards: tuple[int, int] | None
) -> None:
    a = make_array(shards=shards)

    def unexpected(_: Any) -> None:
        pytest.fail("A regular grid should not enumerate chunk sizes")

    for name in ("read_chunk_sizes", "write_chunk_sizes"):
        monkeypatch.setattr(zarr.Array, name, property(unexpected))
    monkeypatch.setattr(type(a._chunk_grid), "chunk_sizes", property(unexpected))
    assert_array_equal(a.lazy[-1:, -1:].result(), DATA[-1:, -1:])
    assert_array_equal(await a.async_array.lazy[-1:, -1:].result(), DATA[-1:, -1:])
    a.resize((3, 5))
    assert_array_equal(a.lazy[:].result(), DATA[:3, :5])


@pytest.mark.parametrize("shards", [None, (8, 8)])
async def test_async_result(
    shards: tuple[int, int] | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = MemoryStore()
    a = make_array(store=store, shards=shards)
    loop = asyncio.get_running_loop()
    get = store.get
    calls = 0

    async def read(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        assert asyncio.get_running_loop() is loop
        calls += 1
        return await get(*args, **kwargs)

    monkeypatch.setattr(store, "get", read)
    view = a.async_array.lazy[1:16:2].oindex[[6, 1, 1], ::-2]
    assert calls == 0
    assert_array_equal(await view.result(), DATA[1:16:2][[6, 1, 1], ::-2])
    assert calls > 0
    assert_array_equal(
        await a.async_array.lazy.vindex[[0, 9], [2, 4]].result(), DATA[[0, 9], [2, 4]]
    )
    scalar = await a.async_array.lazy[2, 3].result()
    assert scalar.shape == ()
    assert scalar == DATA[2, 3]
    before = calls
    assert (await a.async_array.lazy[:0].result()).shape == (0, 13)
    assert calls == before


async def test_cancelled_store_read_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    store = MemoryStore()
    view = make_array(store=store).async_array.lazy[:2]

    async def cancelled(*args: Any, **kwargs: Any) -> None:
        raise asyncio.CancelledError

    monkeypatch.setattr(store, "get", cancelled)
    with pytest.raises(asyncio.CancelledError):
        await view.result()


async def test_existing_views_survive_leaving_config_context() -> None:
    arr = make_array()
    with zarr.config.set({"experimental_lazy_indexing": False}):
        with zarr.config.set({"experimental_lazy_indexing": True}):
            view = arr.lazy[:2]
            async_view = arr.async_array.lazy[:2]
        assert_array_equal(view[1].result(), DATA[1])
        assert_array_equal(await async_view[1].result(), DATA[1])
