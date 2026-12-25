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

indexing = pytest.importorskip("zarr_indexing")
if not hasattr(indexing, "PlanReader"):
    pytest.skip("requires zarr-indexing with PlanReader", allow_module_level=True)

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


@pytest.mark.parametrize("pipeline", ["BatchedCodecPipeline", "FusedCodecPipeline"])
@pytest.mark.parametrize("custom_buffer", [False, True])
def test_sharded_custom_serializer_crops_after_decode(
    pipeline: str, custom_buffer: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    from zarr.codecs import BytesCodec
    from zarr.core.buffer.cpu import NDBuffer

    class Reverse(BytesCodec):
        def _encode_sync(self, x: Any, spec: Any) -> Any:
            return super()._encode_sync(NDBuffer.from_numpy_array(x.as_numpy_array()[::-1]), spec)

        def _decode_sync(self, x: Any, spec: Any) -> Any:
            decoded = super()._decode_sync(x, spec)
            return NDBuffer.from_numpy_array(decoded.as_numpy_array()[::-1])

        async def _decode_partial_single(self, getter: Any, selection: Any, spec: Any) -> Any:
            buf = await getter.get(spec.prototype)
            return None if buf is None else self._decode_sync(buf, spec)[selection]

    config = {"codec_pipeline.path": f"zarr.core.codec_pipeline.{pipeline}"}
    if custom_buffer:

        class CustomBuffer(NDBuffer):
            pass

        monkeypatch.setitem(zarr.registry._ndbuffer_registry, "custom", CustomBuffer)
        config["ndbuffer"] = "custom"

    with zarr.config.set(config):
        a = zarr.create_array(
            {}, data=np.arange(8), chunks=(4,), shards=(8,), serializer=Reverse(), compressors=None
        )
        assert_array_equal(a[:2], [0, 1])
        assert_array_equal(a.lazy[:2].result(), [0, 1])


def test_async_subclass_cannot_bypass_custom_reads() -> None:
    class Custom(zarr.AsyncArray[Any]):
        pass

    a = zarr.create_array({}, data=np.arange(4), chunks=(2,)).async_array
    custom = Custom(a.metadata, a.store_path)
    with pytest.raises(TypeError, match="AsyncArray subclasses"):
        _ = custom.lazy
    assert not isinstance(zarr.Array(custom).lazy.reader, indexing.PlanReader)


def test_array_subclass_keeps_its_indexing() -> None:
    class Scaled(zarr.Array[Any]):
        def __getitem__(self, selection: Any) -> Any:
            return np.asarray(super().__getitem__(selection)) * 10

    raw = zarr.create_array({}, data=np.arange(4), chunks=(4,))
    a = Scaled(raw.async_array)
    view = a.lazy[1:]
    assert_array_equal(view.result(), [10, 20, 30])
    assert_array_equal(view.result(parts=tuple(view.parts())), [10, 20, 30])
    a.lazy.oindex[[0, 2]] = [101, 102]
    assert_array_equal(raw[:], [101, 1, 102, 3])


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


@pytest.mark.parametrize("method", ["from_zarr", "PlanReader"])
def test_incompatible_indexing(monkeypatch: pytest.MonkeyPatch, method: str) -> None:
    from zarr_indexing import LazyArray

    arr = make_array()
    monkeypatch.delattr(LazyArray if method == "from_zarr" else indexing, method)
    for source in (arr, arr.async_array):
        with pytest.raises(AttributeError, match="Upgrade zarr-indexing"):
            _ = source.lazy
    assert_array_equal(arr[:], DATA)


def test_requires_part_reader(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(indexing, "PlanReader", object)
    with pytest.raises(AttributeError, match="Upgrade zarr-indexing"):
        _ = make_array().lazy


async def test_async_lazy_keys_are_rejected_without_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    a = zarr.create_array({}, data=np.arange(8), chunks=(1,), dimension_names=("x",))
    view, indices = a.async_array.lazy, a.lazy

    async def unexpected(*args: Any, **kwargs: Any) -> None:
        pytest.fail("composition must not read an index")

    monkeypatch.setattr(a.store, "get", unexpected)
    selections: tuple[Callable[[], AsyncLazyArray], ...] = (
        lambda: view[indices[1]],
        lambda: view[: indices[1]],
        lambda: view.oindex[indices],
        lambda: view.vindex[[indices[1]]],
        lambda: view.select_by_name({"x": indices}),
    )
    for select in selections:
        with pytest.raises(TypeError, match="Materialize"):
            select()


@pytest.mark.parametrize("shards", [None, ()])
def test_prepared_scalar_preserves_trailing_nul(shards: tuple[()] | None) -> None:
    data = np.array("xyz\0", dtype="T")
    view = zarr.create_array({}, data=data, chunks=(), shards=shards).lazy
    assert view.result().item() == data.item()
    assert view.result(parts=tuple(view.parts())).item() == data.item()


def test_incompatible_grid_api(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delattr(indexing.lazy_array, "PartGrid")
    with pytest.raises(AttributeError, match="Upgrade zarr-indexing"):
        _ = make_array().lazy


@pytest.mark.parametrize("shards", [None, (8,)])
def test_prepared_parts_preserve_duplicate_indices(shards: tuple[int, ...] | None) -> None:
    data = np.arange(19)
    array = zarr.create_array({}, data=data, chunks=(4,), shards=shards)
    indices = [18, 3, 5, 1, 18, 6]
    view = array.lazy.with_parts((5,)).oindex[indices]
    parts = tuple(reversed(tuple(view.parts())))
    assert_array_equal(view.result(parts=parts), data[indices])
    assert_array_equal(view.result(), data[indices])


def test_zarr_plan_reader_rejects_foreign_source() -> None:
    from zarr_indexing import LazyArray

    reader = make_array().lazy.reader
    view = LazyArray.from_numpy(DATA).with_reader(reader)
    with pytest.raises(TypeError, match="Zarr array"):
        view.result()


@pytest.mark.parametrize("dtype", ["T", "U3", "S4"])
async def test_sharded_scalar_string(dtype: str) -> None:
    data = np.array("x", dtype=dtype)
    a = zarr.create_array({}, data=data, chunks=(), shards=())
    for result in (a.lazy.result(), await a.async_array.lazy.result()):
        assert result.shape == ()
        assert_array_equal(result, data)


def test_fused_uses_synchronous_decoder() -> None:
    from zarr.codecs import ZstdCodec

    class SyncOnly(ZstdCodec):
        async def _decode_single(self, *args: Any, **kwargs: Any) -> Any:
            raise NotImplementedError

    with zarr.config.set({"codec_pipeline.path": "zarr.core.codec_pipeline.FusedCodecPipeline"}):
        data = np.arange(4)
        a = zarr.create_array({}, data=data, chunks=(2,), compressors=SyncOnly())
        assert_array_equal(a[:], data)
        assert_array_equal(a.lazy[:].result(), data)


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
def test_nested_shard_skips_unselected_leaves(run_selector: Any, pipeline: str) -> None:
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
        runs = run_selector([7, 2], [8, 3])
        assert_array_equal(a.lazy.oindex[runs].result(), [8, 3])


@pytest.mark.parametrize("sources", [1, 2, 4])
async def test_starts_io_after_one_shared_window(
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
    with (
        zarr.config.set({"async.concurrency": 4}),
        pytest.raises(OSError, match="shard failed") as exc,
    ):
        await a.async_array.lazy.result()
    assert attempts == 1
    assert exc.value.__cause__ is None
    assert exc.traceback[-1].name == "fail"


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
async def test_nested_shard_skips_corrupt_gap(run_selector: Any, pipeline: str) -> None:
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
        runs = run_selector([3, 0, 3], [4, 1, 4])
        assert_array_equal(a.oindex[np.array([3, 0, 3])], [4, 1, 4])
        assert_array_equal(await a.async_array.lazy.oindex[runs].result(), [4, 1, 4])
        with pytest.raises(ValueError, match="checksum"):
            a[1:2]
        with pytest.raises(ValueError, match="checksum"):
            await a.async_array.lazy[1:2].result()


@pytest.mark.parametrize("location", ["start", "end"])
def test_nested_shard_ranges(
    run_selector: Any, monkeypatch: pytest.MonkeyPatch, location: Literal["start", "end"]
) -> None:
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
    runs = run_selector([0, 3, 7, 0], [1, 4, 8, 1])
    assert_array_equal(a.lazy.oindex[runs].result(), [1, 4, 8, 1])
    # Load the outer index and one complete parent, even with zero gap.
    parent_bytes = (
        middle._shard_index_size((2,)) + 2 * leaf._shard_index_size((4,)) + 8 * data.itemsize
    )
    assert sizes == [middle._shard_index_size((2,)), parent_bytes]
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


def test_nested_empty_payload_is_present(monkeypatch: pytest.MonkeyPatch) -> None:
    from zarr.abc.store import RangeByteRequest
    from zarr.codecs import BytesCodec, GzipCodec, ShardingCodec

    class Empty(GzipCodec):
        def _decode_sync(self, x: Any, spec: Any) -> Any:
            if len(x) == 0:
                return spec.prototype.buffer.from_bytes(b"\x07")
            return super()._decode_sync(x, spec)

    inner = ShardingCodec(
        chunk_shape=(1,),
        codecs=[BytesCodec(), Empty()],
        index_codecs=[BytesCodec()],
        index_location="start",
    )
    store: dict[str, Any] = {}
    a = zarr.create_array(
        store,
        data=np.arange(1, 17, dtype="u1"),
        chunks=(8,),
        shards=(16,),
        serializer=inner,
        compressors=None,
    )
    # A foreign writer encoded the first value in zero bytes. Keep its offset.
    store["c/0"].as_numpy_array()[8:16] = 0
    get = a.store.get

    async def checked(*args: Any, **kwargs: Any) -> Any:
        byte_range = kwargs.get("byte_range")
        if isinstance(byte_range, RangeByteRequest):
            assert byte_range.start < byte_range.end
        return await get(*args, **kwargs)

    monkeypatch.setattr(a.store, "get", checked)
    assert_array_equal(a.lazy[:1].result(), [7])
    assert_array_equal(a.lazy[:2].result(), [7, 2])


def test_changed_fused_pipeline_keeps_sync_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    from zarr.codecs import ZstdCodec

    with zarr.config.set({"codec_pipeline.path": "zarr.core.codec_pipeline.FusedCodecPipeline"}):
        a = zarr.create_array(
            {}, data=np.arange(8), chunks=(2,), shards=(8,), compressors=ZstdCodec()
        )

    async def unexpected(*args: Any) -> Any:
        raise AssertionError("Fused reads should still use the synchronous codec")

    monkeypatch.setattr(ZstdCodec, "decode", unexpected)
    assert_array_equal(a[:], np.arange(8))
    assert_array_equal(a.lazy[:].result(), np.arange(8))


@pytest.mark.parametrize(("width", "bound"), [(1, 9), (131072, 8)])
async def test_lazy_limits_decoded_buffers_per_job(
    monkeypatch: pytest.MonkeyPatch, width: int, bound: int
) -> None:
    from zarr.codecs import ZstdCodec

    data = np.broadcast_to(np.arange(1, 34, dtype="i8")[:, None], (33, width)).copy()
    a = zarr.create_array(
        {}, data=data, chunks=(1, width), shards=data.shape, compressors=ZstdCodec()
    )
    decode = ZstdCodec._decode_sync
    calls = 0

    def count(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return decode(*args, **kwargs)

    # Run each job before the next one starts, as when other workers are busy.
    async def inline(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        before = calls
        result = fn(*args, **kwargs)
        assert calls - before <= bound
        return result

    monkeypatch.setattr(ZstdCodec, "_decode_sync", count)
    monkeypatch.setattr(asyncio, "to_thread", inline)
    with zarr.config.set({"async.concurrency": 4}):
        assert_array_equal(await a.async_array.lazy[:, 0].result(), data[:, 0])
    assert calls == len(data)


@pytest.mark.parametrize("workers", [1, 2])
def test_cancel_stops_lazy_shard_batch(monkeypatch: pytest.MonkeyPatch, workers: int) -> None:
    from threading import Barrier, Event

    from zarr.codecs import ZstdCodec

    # Fixed strides would send all present chunks to just one of two workers.
    data = np.arange(32)
    data[::2] = 0
    a = zarr.create_array(
        {}, data=data, chunks=(1,), shards=(32,), compressors=ZstdCodec(), fill_value=0
    )
    decode = ZstdCodec._decode_sync
    release = Event()
    started = Barrier(workers + 1, timeout=5)
    calls: list[None] = []

    async def cancel() -> None:
        def pause(*args: Any, **kwargs: Any) -> Any:
            calls.append(None)
            if not release.is_set():
                started.wait()
                assert release.wait(5)
            return decode(*args, **kwargs)

        monkeypatch.setattr(ZstdCodec, "_decode_sync", pause)
        task = asyncio.create_task(a.async_array.lazy.result())
        try:
            await asyncio.to_thread(started.wait)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            release.set()

    with zarr.config.set({"async.concurrency": workers}):
        asyncio.run(cancel())  # Wait for the loop's worker threads to exit.
    assert len(calls) == workers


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


@pytest.mark.parametrize("shape", [(256,), (16, 16)])
async def test_stream_independent_shards(
    shape: tuple[int, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    from zarr_indexing import iteration

    data = np.arange(256).reshape(shape)
    a = zarr.create_array({}, data=data, chunks=(1,) * data.ndim, shards=(4,) * data.ndim)
    project = iteration.iter_chunk_reads
    get = a.store.get
    planned = 0

    def observe(*args: Any) -> Any:
        nonlocal planned
        for piece in project(*args):
            planned += 1
            yield piece

    async def read(*args: Any, **kwargs: Any) -> Any:
        assert planned < data.size
        monkeypatch.setattr(a.store, "get", get)
        return await get(*args, **kwargs)

    monkeypatch.setattr(iteration, "iter_chunk_reads", observe)
    monkeypatch.setattr(a.store, "get", read)
    with zarr.config.set({"async.concurrency": 2}):
        assert_array_equal(await a.async_array.lazy.result(), data)


async def test_start_independent_shards_before_sharing_workers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from zarr.codecs import ZstdCodec

    data = np.arange(1, 13)
    a = zarr.create_array({}, data=data, chunks=(1,), shards=(4,), compressors=ZstdCodec())
    waiting: set[str] = set()
    started = asyncio.Event()
    get = a.store.get

    async def hold(key: str, *args: Any, **kwargs: Any) -> Any:
        waiting.add(key)
        if len(waiting) == 3:
            started.set()
        await asyncio.wait_for(started.wait(), 3)
        return await get(key, *args, **kwargs)

    monkeypatch.setattr(a.store, "get", hold)
    with zarr.config.set({"async.concurrency": 4}):
        assert_array_equal(await a.async_array.lazy.result(), data)


async def test_lazy_preserves_compact_grids(monkeypatch: pytest.MonkeyPatch) -> None:
    from zarr.core.common import RunLengthEdges

    def fail(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("expanded the grid")

    n = 2**40
    with zarr.config.set({"array.rectilinear_chunks": True}):
        a = zarr.create_array(
            {},
            shape=(n + 2,),
            chunks=(RunLengthEdges([(1, n), (2, 1)]),),
            dtype="u1",
            compressors=None,
        )
        monkeypatch.setattr(RunLengthEdges, "expand", fail)
        a.lazy[-1] = 2
        assert a.lazy[-1].result() == 2
        assert_array_equal(await a.async_array.lazy[-2:].result(), [0, 2])
        a.lazy.with_parts((4,)).oindex[[0, n + 1]] = 5
        assert_array_equal(a.lazy.oindex[[0, n, n + 1]].result(), [5, 0, 5])


async def test_custom_buffer_stays_on_its_owner_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    from threading import get_ident

    from zarr.codecs import ZstdCodec
    from zarr.core.buffer.cpu import NDBuffer

    class Owner(NDBuffer):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.owner = get_ident()

        def as_numpy_array(self) -> Any:
            assert self.owner == get_ident()
            return super().as_numpy_array()

    monkeypatch.setitem(zarr.registry._ndbuffer_registry, "owner", Owner)
    with zarr.config.set({"ndbuffer": "owner", "async.concurrency": 2}):
        data = np.arange(16)
        a = zarr.create_array({}, data=data, chunks=(1,), shards=(8,), compressors=ZstdCodec())
        assert_array_equal(a.lazy[:].result(), data)
        assert_array_equal(await a.async_array.lazy[:].result(), data)


@pytest.mark.parametrize("dense", [0, 3])
@pytest.mark.parametrize("sparse", [False, True])
async def test_sparse_shards_release_decode_workers(
    monkeypatch: pytest.MonkeyPatch, dense: int, sparse: bool
) -> None:
    from threading import Barrier, local

    from zarr.codecs import ZstdCodec

    data = np.zeros((4, 64), dtype="i1")
    if sparse:
        data[:, 0] = 100
    data[dense] = np.arange(1, 65)
    a = zarr.create_array({}, data=data, chunks=(1, 1), shards=(1, 64), compressors=ZstdCodec())
    decode = ZstdCodec._decode_sync
    started = Barrier(4, timeout=5)
    thread = local()

    def hold(self: ZstdCodec, *args: Any, **kwargs: Any) -> Any:
        block = decode(self, *args, **kwargs)
        if block.as_numpy_array().item() != 100 and not hasattr(thread, "seen"):
            thread.seen = True
            started.wait()
        return block

    monkeypatch.setattr(ZstdCodec, "_decode_sync", hold)
    with zarr.config.set({"async.concurrency": 4}):
        assert_array_equal(await a.async_array.lazy[:].result(), data)


def test_nested_reads_share_eager_requests(monkeypatch: pytest.MonkeyPatch) -> None:
    import weakref
    from collections import Counter

    from zarr.codecs import BytesCodec, ShardingCodec
    from zarr.experimental import gather

    data = np.arange(1, 4097, dtype="i4")
    a = zarr.create_array(
        {},
        data=data,
        chunks=(512,),
        shards=data.shape,
        serializer=ShardingCodec(chunk_shape=(64,), codecs=[BytesCodec()]),
        compressors=None,
    )
    requests: Counter[Any] = Counter()
    refs = []
    get = a.store.get

    async def record(key: str, prototype: Any = None, byte_range: Any = None) -> Any:
        buf = await get(key, prototype=prototype, byte_range=byte_range)
        assert buf is not None
        requests[key, byte_range] += 1
        refs.append(weakref.ref(buf))
        return buf

    monkeypatch.setattr(a.store, "get", record)
    # Touching every parent takes one full-shard GET. For six parents,
    # the store can merge all six, split them in pairs, or leave gaps.
    cases = [
        (a, slice(None, None, 512), 1),
        (a, slice(512, 3584, 512), 2),
        (a.with_config({"sharding_coalesce_max_bytes": 5000}), slice(512, 3584, 512), 4),
        (a.with_config({"sharding_coalesce_max_gap_bytes": 0}), slice(0, None, 1024), 5),
    ]
    for array, key, count in cases:
        requests.clear()
        expected = data[key]
        assert_array_equal(array[key], expected)
        eager = requests.copy()
        assert eager.total() == count
        requests.clear()
        view = array.lazy[key]
        assert_array_equal(view.result(), expected)
        assert requests == eager
        requests.clear()
        first, second = gather([view, view[::-1]])
        assert_array_equal(first, expected)
        assert_array_equal(second, expected[::-1])
        assert requests == eager
    assert all(ref() is None for ref in refs)


@pytest.mark.parametrize("shards", [None, (16,), (512,)])
@pytest.mark.parametrize("many", [False, True])
async def test_large_raw_lazy_read_yields(
    monkeypatch: pytest.MonkeyPatch, shards: Any, many: bool
) -> None:
    from zarr_indexing.iteration import ChunkRead

    from zarr.experimental import gather_async

    data = np.arange(1, 513, dtype="i4")
    a = zarr.create_array({}, data=data, chunks=(1,), shards=shards, compressors=None)
    loop = asyncio.get_running_loop()
    seen = []
    calls = 0
    place = ChunkRead.place

    def observe(*args: Any) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            loop.call_soon(lambda: seen.append(calls))
        place(*args)

    monkeypatch.setattr(ChunkRead, "place", observe)
    with zarr.config.set({"async.concurrency": 2}):
        view = a.async_array.lazy[::-1]
        if many:
            result, other = await gather_async([view, a.lazy[::2]])
            assert_array_equal(other, data[::2])
        else:
            result = await view.result()
        assert_array_equal(result, data[::-1])
    assert seen
    assert seen[0] < data.size


@pytest.mark.parametrize("pipeline", ["BatchedCodecPipeline", "FusedCodecPipeline"])
async def test_shard_skips_corrupt_gap(pipeline: str) -> None:
    from zarr.codecs import Crc32cCodec

    store: dict[str, Any] = {}
    with zarr.config.set({"codec_pipeline.path": f"zarr.core.codec_pipeline.{pipeline}"}):
        data = np.arange(1, 17, dtype="u1")
        a = zarr.create_array(
            store, data=data, chunks=(1,), shards=(16,), compressors=Crc32cCodec()
        )
        # Each chunk has one payload byte and four checksum bytes.
        store["c/0"].as_numpy_array()[5] ^= 255
        runs = np.array([3, 0, 3])
        assert_array_equal(await a.async_array.lazy.oindex[runs].result(), [4, 1, 4])
        with pytest.raises(ValueError, match="checksum"):
            await a.async_array.lazy[1:2].result()
