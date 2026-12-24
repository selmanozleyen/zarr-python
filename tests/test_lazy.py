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
from zarr.experimental import AsyncLazyArray
from zarr.storage import LoggingStore, MemoryStore
from zarr.testing.strategies import (
    orthogonal_indices,
    rectilinear_arrays,
    sharded_arrays,
    simple_arrays,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from typing import Literal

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


@pytest.mark.parametrize("convert", [False, True])
def test_sync_result_schedules_multiple_chunks(
    convert: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    store = MemoryStore()
    view = make_array(store=store).lazy[:]
    get = store.get
    started = asyncio.Event()
    active = peak = 0

    async def read(*args: Any, **kwargs: Any) -> Any:
        nonlocal active, peak
        active += 1
        peak = max(active, peak)
        if active == 2:
            started.set()
        try:
            await asyncio.wait_for(started.wait(), timeout=3)
            return await get(*args, **kwargs)
        finally:
            active -= 1

    monkeypatch.setattr(store, "get", read)
    with zarr.config.set({"async.concurrency": 2}):
        assert_array_equal(np.asarray(view) if convert else view.result(), DATA)
    assert peak == 2


@pytest.mark.parametrize("method", ["from_zarr", "with_plan_executor"])
def test_incompatible_indexing(monkeypatch: pytest.MonkeyPatch, method: str) -> None:
    from zarr_indexing import LazyArray

    arr = make_array()
    monkeypatch.delattr(LazyArray, method)
    for source in (arr, arr.async_array):
        with pytest.raises(AttributeError, match="Upgrade zarr-indexing"):
            _ = source.lazy
    assert_array_equal(arr[:], DATA)


def test_zarr_plan_executor_rejects_foreign_source() -> None:
    from zarr_indexing import LazyArray

    executor = make_array().lazy.plan_executor
    assert executor is not None
    view = LazyArray.from_numpy(DATA).with_plan_executor(executor)
    with pytest.raises(TypeError, match="Zarr array"):
        view.result()


@pytest.mark.parametrize("dtype", ["T", "U3", "S4"])
async def test_sharded_scalar_string(dtype: str) -> None:
    data = np.array("x", dtype=dtype)
    a = zarr.create_array({}, data=data, chunks=(), shards=())
    for result in (a.lazy.result(), await a.async_array.lazy.result()):
        assert result.shape == ()
        assert_array_equal(result, data)


@pytest.mark.parametrize("pipeline", ["BatchedCodecPipeline", "FusedCodecPipeline"])
def test_sharded_reads_keep_pipeline_codec_semantics(
    pipeline: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zarr.codecs import ZstdCodec

    data = np.arange(1, 9)
    store = MemoryStore()
    with zarr.config.set({"codec_pipeline.path": f"zarr.core.codec_pipeline.{pipeline}"}):
        zarr.create_array(store, data=data, chunks=(2,), shards=(8,), compressors=ZstdCodec())
        # Existing Fused shards were written using the single-chunk methods.
        # An override of only the batch method must not change that dispatch.
        calls = []
        decode = ZstdCodec.decode

        async def observe(self: ZstdCodec, batch: Any) -> Any:
            calls.append(1)
            return await decode(self, batch)

        monkeypatch.setattr(ZstdCodec, "decode", observe)
        a = zarr.open_array(store, mode="r")
        for read in (lambda: a[:], a.lazy.result):
            calls.clear()
            assert_array_equal(read(), data)
            assert bool(calls) == (pipeline == "BatchedCodecPipeline")


@pytest.mark.parametrize("pipeline", ["BatchedCodecPipeline", "FusedCodecPipeline"])
def test_nested_shard_skips_unselected_leaves(pipeline: str) -> None:
    from zarr_indexing import Intervals

    from zarr.codecs import BytesCodec, ShardingCodec, ZstdCodec

    inner = ShardingCodec(chunk_shape=(1,), codecs=[BytesCodec(), ZstdCodec()])
    store: dict[str, Any] = {}
    with zarr.config.set({"codec_pipeline.path": f"zarr.core.codec_pipeline.{pipeline}"}):
        a = zarr.create_array(
            store,
            data=np.arange(1, 17),
            chunks=(8,),
            shards=(16,),
            serializer=inner,
            compressors=None,
        )
        # Damage the first leaf. Reading the third must not decode the first.
        store["c/0"].as_numpy_array()[0] ^= 255
        assert_array_equal(a[2:3], [3])
        assert_array_equal(a.lazy[2:3].result(), [3])
        runs = Intervals([7, 2], [8, 3])
        assert_array_equal(a.lazy.oindex[runs].result(), [8, 3])


@pytest.mark.parametrize("sources", [1, 2, 4])
async def test_starts_io_after_one_pool_of_projections(
    monkeypatch: pytest.MonkeyPatch,
    sources: int,
) -> None:
    from zarr_indexing import iteration

    data = np.arange(32)
    arrays = [
        zarr.create_array({}, data=data, chunks=(1,), compressors=None) for _ in range(sources)
    ]
    project = iteration.iter_chunk_reads
    get = MemoryStore.get
    planned = 0
    starts = []

    def observe(*args: Any) -> Any:
        nonlocal planned
        for piece in project(*args):
            planned += 1
            yield piece

    async def read(*args: Any, **kwargs: Any) -> Any:
        starts.append(planned)
        return await get(*args, **kwargs)

    monkeypatch.setattr(iteration, "iter_chunk_reads", observe)
    monkeypatch.setattr(MemoryStore, "get", read)
    with zarr.config.set({"async.concurrency": 3}):
        if sources == 1:
            assert_array_equal(await arrays[0].async_array.lazy.result(), data)
        else:
            from zarr.experimental import gather_async

            results = await gather_async([a.lazy[:] for a in arrays])
            assert_array_equal(results, [data] * sources)
    assert starts[0] <= 3
    assert planned == len(data) * sources


async def test_shared_shard_failure_is_not_retried(monkeypatch: pytest.MonkeyPatch) -> None:
    store = MemoryStore()
    a = make_array(store=store, shards=(20, 16))
    attempts = 0

    async def fail(*args: Any, **kwargs: Any) -> Any:
        nonlocal attempts
        attempts += 1
        await asyncio.sleep(0)
        raise OSError("shard failed")

    monkeypatch.setattr(store, "get", fail)
    with zarr.config.set({"async.concurrency": 4}), pytest.raises(OSError, match="shard failed"):
        await a.async_array.lazy.result()
    assert attempts == 1


def test_fused_full_shard_uses_bulk_decode(monkeypatch: pytest.MonkeyPatch) -> None:
    from zarr.codecs import ShardingCodec

    with zarr.config.set({"codec_pipeline.path": "zarr.core.codec_pipeline.FusedCodecPipeline"}):
        data = np.arange(4096, dtype="i4")
        a = zarr.create_array(
            {},
            data=data,
            chunks=(4,),
            shards=data.shape,
            compressors=None,
            dimension_names=("time",),
        )
        original = ShardingCodec._decode_full_shard_bulk_if_uncompressed
        used = []

        def observe(self: ShardingCodec, *args: Any, **kwargs: Any) -> Any:
            result = original(self, *args, **kwargs)
            used.append(result is not None)
            return result

        monkeypatch.setattr(ShardingCodec, "_decode_full_shard_bulk_if_uncompressed", observe)
        assert_array_equal(a.lazy[:].result(), data)
        assert used == [True]
        assert_array_equal(a.lazy[::-1].result(), data[::-1])


@pytest.mark.parametrize("nested", [False, True])
async def test_custom_shard_decodes_share_worker_budget(nested: bool) -> None:
    from zarr.codecs import BytesCodec, GzipCodec, ShardingCodec

    active = peak = 0

    class CustomGzip(GzipCodec):
        async def _decode_single(self, *args: Any, **kwargs: Any) -> Any:
            nonlocal active, peak
            active += 1
            peak = max(active, peak)
            try:
                await asyncio.sleep(0)
                return await super()._decode_single(*args, **kwargs)
            finally:
                active -= 1

    data = np.arange(16)
    with zarr.config.set({"async.concurrency": 2, "codec_pipeline.batch_size": 4}):
        if nested:
            inner = ShardingCodec(chunk_shape=(1,), codecs=[BytesCodec(), CustomGzip()])
            a = zarr.create_array(
                {}, data=data, chunks=(4,), shards=(16,), serializer=inner, compressors=None
            )
        else:
            a = zarr.create_array(
                {}, data=data, chunks=(1,), shards=(16,), compressors=CustomGzip()
            )
        assert_array_equal(await a.async_array.lazy.result(), data)
    assert peak == 2


@pytest.mark.parametrize("pipeline", ["BatchedCodecPipeline", "FusedCodecPipeline"])
async def test_nested_shard_skips_corrupt_gap(pipeline: str) -> None:
    from zarr_indexing import Intervals

    from zarr.codecs import BytesCodec, Crc32cCodec, ShardingCodec

    inner = ShardingCodec(chunk_shape=(1,), codecs=[BytesCodec(), Crc32cCodec()])
    middle = ShardingCodec(chunk_shape=(4,), codecs=[inner], index_location="start")
    store: dict[str, Any] = {}
    with zarr.config.set({"codec_pipeline.path": f"zarr.core.codec_pipeline.{pipeline}"}):
        data = np.arange(1, 17, dtype="u1")
        a = zarr.create_array(
            store, data=data, chunks=(8,), shards=(16,), serializer=middle, compressors=None
        )
        # The middle index precedes its two children. Each leaf has a one-byte
        # payload and four checksum bytes. Damage the second leaf.
        store["c/0"].as_numpy_array()[middle._shard_index_size((2,)) + 5] ^= 255
        runs = Intervals([3, 0, 3], [4, 1, 4])
        assert_array_equal(a.oindex[np.array([3, 0, 3])], [4, 1, 4])
        assert_array_equal(await a.async_array.lazy.oindex[runs].result(), [4, 1, 4])
        with pytest.raises(ValueError, match="checksum"):
            a[1:2]
        with pytest.raises(ValueError, match="checksum"):
            await a.async_array.lazy[1:2].result()


@pytest.mark.parametrize("location", ["start", "end"])
def test_nested_shard_ranges(
    monkeypatch: pytest.MonkeyPatch, location: Literal["start", "end"]
) -> None:
    from zarr_indexing import Intervals

    from zarr.codecs import BytesCodec, ShardingCodec

    leaf = ShardingCodec(chunk_shape=(1,), codecs=[BytesCodec()], index_location=location)
    middle = ShardingCodec(chunk_shape=(4,), codecs=[leaf])
    data = np.arange(1, 17, dtype="i4")
    a = zarr.create_array(
        {},
        data=data,
        chunks=(8,),
        shards=(16,),
        serializer=middle,
        compressors=None,
        config={"sharding_coalesce_max_gap_bytes": 0},
    )
    sizes = []
    get = a.store.get

    async def record(*args: Any, **kwargs: Any) -> Any:
        buf = await get(*args, **kwargs)
        assert buf is not None
        sizes.append(len(buf))
        return buf

    monkeypatch.setattr(a.store, "get", record)
    runs = Intervals([0, 3, 7, 0], [1, 4, 8, 1])
    assert_array_equal(a.lazy.oindex[runs].result(), [1, 4, 8, 1])
    # One outer index, one middle index, two inner indexes and three leaf payloads.
    assert (
        sum(sizes)
        == 2 * middle._shard_index_size((2,)) + 2 * leaf._shard_index_size((4,)) + 3 * data.itemsize
    )
    sizes.clear()
    assert_array_equal(a.lazy[:].result(), data)
    assert len(sizes) == 1


@pytest.mark.parametrize("pipeline", ["BatchedCodecPipeline", "FusedCodecPipeline"])
@pytest.mark.parametrize("offset_byte", [0, 255])
def test_nested_corrupt_offset_is_not_missing(pipeline: str, offset_byte: int) -> None:
    from zarr.codecs import BytesCodec, ShardingCodec

    store: dict[str, Any] = {}
    inner = ShardingCodec(
        chunk_shape=(1,), codecs=[BytesCodec()], index_codecs=[BytesCodec()], index_location="start"
    )
    with zarr.config.set({"codec_pipeline.path": f"zarr.core.codec_pipeline.{pipeline}"}):
        a = zarr.create_array(
            store,
            data=np.arange(1, 17, dtype="i4"),
            chunks=(8,),
            shards=(16,),
            serializer=inner,
            compressors=None,
        )
        # Point inside the index or set only the offset to the missing sentinel.
        store["c/0"].as_numpy_array().view("u1")[:8] = offset_byte
        for view in (a.lazy[:1], a.lazy[:]):
            with pytest.raises(ValueError, match="Nested chunk range"):
                view.result()


def test_changed_inner_pipeline(monkeypatch: pytest.MonkeyPatch) -> None:
    from zarr.core.codec_pipeline import BatchedCodecPipeline

    class CustomPipeline(BatchedCodecPipeline):
        async def read(self, *args: Any, **kwargs: Any) -> Any:
            result = await super().read(*args, **kwargs)
            args[1].as_numpy_array()[:] += 100
            return result

    a = zarr.create_array({}, data=np.arange(8), chunks=(2,), shards=(8,), compressors=None)
    monkeypatch.setitem(zarr.registry._pipeline_registry, "custom", CustomPipeline)
    with zarr.config.set({"codec_pipeline.path": "custom"}):
        expected = np.arange(8) + 100
        assert_array_equal(a[:], expected)
        assert_array_equal(a.lazy[:].result(), expected)


def test_lazy_byteswap_window(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    from zarr.codecs import BytesCodec

    data = np.arange(1024, dtype="i8")
    a = zarr.create_array(
        {},
        data=data,
        chunks=data.shape,
        shards=data.shape,
        serializer=BytesCodec(endian="big" if sys.byteorder == "little" else "little"),
        compressors=None,
    )
    sizes = []
    decode = BytesCodec._decode_sync

    def observe(self: BytesCodec, buf: Any, spec: Any) -> Any:
        if spec.dtype.to_native_dtype() == data.dtype:
            sizes.append(len(buf))
        return decode(self, buf, spec)

    monkeypatch.setattr(BytesCodec, "_decode_sync", observe)
    assert_array_equal(a.lazy[42:43].result(), data[42:43])
    assert sizes == [data.itemsize]
