"""Tests for the experimental `zarr.experimental.gather`."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import hypothesis.extra.numpy as npst
import hypothesis.strategies as st
import numpy as np
import pytest
from hypothesis import given, settings
from numpy.testing import assert_array_equal

import zarr
from zarr.errors import ChunkNotFoundError
from zarr.experimental import gather, gather_async
from zarr.storage import LoggingStore, MemoryStore
from zarr.testing.strategies import rectilinear_arrays, sharded_arrays, simple_arrays

if TYPE_CHECKING:
    from pathlib import Path

    from zarr.types import AnyArray

zarr_indexing = pytest.importorskip("zarr_indexing")
if not hasattr(zarr_indexing, "PlanReader"):
    pytest.skip("requires zarr-indexing with PlanReader", allow_module_level=True)
selections = pytest.importorskip("zarr_indexing.testing.strategies")

pytestmark = pytest.mark.filterwarnings(
    "ignore::zarr.core.dtype.common.UnstableSpecificationWarning"
)

any_array = st.one_of(
    simple_arrays(shapes=npst.array_shapes(max_dims=3, min_side=1, max_side=10)),
    rectilinear_arrays(shapes=npst.array_shapes(max_dims=3, min_side=1, max_side=20)),
    sharded_arrays(shapes=npst.array_shapes(min_dims=1, max_dims=3, min_side=1, max_side=8)),
)
DATA = np.arange(17 * 13, dtype="int32").reshape(17, 13)


def make_array(store: Any = None, **kwargs: Any) -> AnyArray:
    arr = zarr.create_array(
        store if store is not None else {}, shape=DATA.shape, chunks=(4, 4), dtype="int32", **kwargs
    )
    arr[:] = DATA
    return arr


@st.composite
def views(draw: st.DrawFn, zarray: Any) -> Any:
    mode = draw(st.sampled_from(["basic", "orthogonal", "vectorized"]))
    if mode == "basic":
        return zarray.lazy[draw(selections.basic_selections(zarray.shape))]
    if mode == "orthogonal":
        return zarray.lazy.oindex[draw(selections.orthogonal_selections(zarray.shape))]
    return zarray.lazy.vindex[draw(selections.vectorized_selections(zarray.shape))]


@settings(deadline=None)
@given(data=st.data())
def test_matches_result(data: st.DataObject) -> None:
    # One array per example: the strategies reuse a single store, so a second draw overwrites it.
    zarray = data.draw(any_array)
    picked = data.draw(st.lists(views(zarray), min_size=1, max_size=4))
    for got, view in zip(gather(picked), picked, strict=True):
        assert_array_equal(got, view.with_reader(zarr_indexing.basic_reader).result())


def test_several_arrays() -> None:
    a = make_array()
    b = make_array(shards=(8, 8))
    got = gather([a.lazy[1:5], b.lazy.oindex[[16, 2], :], a.lazy[::-4, 3]])
    assert_array_equal(got[0], DATA[1:5])
    assert_array_equal(got[1], DATA[[16, 2]])
    assert_array_equal(got[2], DATA[::-4, 3])


@pytest.mark.parametrize("shards", [None, (8, 8)])
def test_reads_each_chunk_once(shards: tuple[int, ...] | None) -> None:
    store = LoggingStore(store=MemoryStore())
    arr = make_array(store, shards=shards)
    view = arr.lazy[2:10, 1:9]
    store.counter.clear()
    view.result()
    once = store.counter["get"]
    store.counter.clear()
    results = gather([view, view, arr.lazy[3:9, 2:8]])
    assert store.counter["get"] <= once
    assert_array_equal(results[0], DATA[2:10, 1:9])
    assert_array_equal(results[2], DATA[3:9, 2:8])


def test_missing_chunks() -> None:
    arr = zarr.create_array({}, shape=(8,), chunks=(4,), dtype="int32", fill_value=7)
    arr[:4] = 1
    assert_array_equal(gather([arr.lazy[2:6]])[0], [1, 1, 7, 7])
    strict = arr.with_config({"read_missing_chunks": False})
    with pytest.raises(ChunkNotFoundError, match="c/1"):
        gather([strict.lazy[2:6]])


@pytest.mark.parametrize("shards", [None, (8192,)])
def test_sparse_missing_chunk_broadcasts_fill(
    run_selector: Any, monkeypatch: pytest.MonkeyPatch, shards: tuple[int, ...] | None
) -> None:
    arr = zarr.create_array(
        {}, shape=(8192,), chunks=(4096,), shards=shards, dtype="i8", fill_value=-3
    )
    view = arr.lazy.oindex[run_selector([0, 4095], [1, 4096])]
    out = np.zeros(4, dtype="f8")
    full = np.full

    def checked(shape: Any, *args: Any, **kwargs: Any) -> Any:
        assert shape != (4096,), "allocated the gap between two runs in a missing chunk"
        return full(shape, *args, **kwargs)

    monkeypatch.setattr(np, "full", checked)
    gather([view], out=[out[::2]])
    assert_array_equal(out, [-3, 0, -3, 0])


def test_integer_axis_with_repeated_runs(
    run_selector: Any,
) -> None:
    a = make_array(shards=(8, 8))
    runs = run_selector([7, 0, 7], [11, 3, 11])
    row, col = gather([a.lazy.oindex[2, runs], a.lazy.oindex[runs, 1]])
    idx = np.r_[7:11, 0:3, 7:11]
    assert_array_equal(row, DATA[2, idx])
    assert_array_equal(col, DATA[idx, 1])


def test_zarr_v2_fortran_order() -> None:
    arr = zarr.create_array(
        {}, shape=DATA.shape, chunks=(4, 4), dtype="int32", zarr_format=2, order="F"
    )
    arr[:] = DATA
    assert_array_equal(gather([arr.lazy[1:15:3, ::-2]])[0], DATA[1:15:3, ::-2])


def test_empty_and_scalar_views() -> None:
    arr = make_array()
    empty, scalar = gather([arr.lazy[3:3], arr.lazy[4, 5]])
    assert empty.shape == (0, 13)
    assert scalar.shape == ()
    assert scalar == DATA[4, 5]


async def test_gather_mixed_views() -> None:
    arr = make_array()
    views = (arr.lazy[0:2], arr.async_array.lazy[2:4])
    for first, second in (gather(views), await gather_async(views)):
        assert_array_equal(first, DATA[:2])
        assert_array_equal(second, DATA[2:4])


def test_gather_does_not_bypass_array_subclasses() -> None:
    class Scaled(zarr.Array[Any]):
        def __getitem__(self, selection: Any) -> Any:
            return np.asarray(super().__getitem__(selection)) * 10

    a = Scaled(make_array().async_array)
    for view in (a.lazy, zarr_indexing.LazyArray.from_zarr(a)):
        with pytest.raises(TypeError, match="subclasses"):
            gather([view])


def test_rejects_views_of_other_arrays() -> None:
    with pytest.raises(TypeError, match="Zarr array"):
        gather([zarr_indexing.LazyArray.from_numpy(DATA)[0:2]])


@pytest.mark.parametrize("shards", [None, (8, 8)])
def test_fused_pipeline(shards: tuple[int, ...] | None) -> None:
    with zarr.config.set({"codec_pipeline.path": "zarr.core.codec_pipeline.FusedCodecPipeline"}):
        arr = make_array(shards=shards)
        got = gather([arr.lazy[2:10, 1:9], arr.lazy.vindex[[0, 16], [12, 3]]])
    assert_array_equal(got[0], DATA[2:10, 1:9])
    assert_array_equal(got[1], DATA[[0, 16], [12, 3]])


async def test_async_views() -> None:
    store = LoggingStore(store=MemoryStore())
    a = make_array(store=store)
    view = a.async_array.lazy[:3, :4]
    store.counter.clear()
    with pytest.raises(TypeError, match="sequence of views"):
        await gather_async(view)  # type: ignore[arg-type]
    assert store.counter["get"] == 0
    x, y = await gather_async([view, a.lazy[1:4, :4]])
    assert store.counter["get"] == 1
    assert_array_equal(x, DATA[:3, :4])
    assert_array_equal(y, DATA[1:4, :4])


async def test_async_interval_view(
    run_selector: Any,
) -> None:
    a = make_array(shards=(8, 8)).async_array
    runs = run_selector([8, 1, 8], [10, 4, 10])
    view = a.lazy.oindex[runs, :][:, ::-2]
    expected = DATA[np.r_[8:10, 1:4, 8:10], ::-2]
    assert_array_equal(await view.result(), expected)
    out = np.empty_like(expected)
    (actual,) = await gather_async([view], out=[out])
    assert actual is out
    assert_array_equal(out, expected)


def test_out_fills_regions_of_one_batch_buffer(
    run_selector: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    # A CSR batch with empty rows, repeated rows and out-of-order runs.
    rng = np.random.default_rng(42)
    nnz_per_row = rng.integers(0, 5, size=40)
    indptr = np.concatenate([[0], np.cumsum(nnz_per_row)])
    values = rng.random(int(indptr[-1])).astype("float32")
    data = zarr.create_array({}, shape=values.shape, chunks=(8,), shards=(32,), dtype="float32")
    data[:] = values
    columns = rng.integers(0, 6, size=values.size, dtype="int32")
    indices = zarr.create_array({}, data=columns, chunks=(9,))
    x = zarr.create_array({}, shape=(40, 6), chunks=(4, 6), dtype="int32")
    x[:] = np.arange(240, dtype="int32").reshape(40, 6)

    rows = np.array([3, 0, 17, 1, 2, 1, 31, 39, 12])
    lo, hi = indptr[rows], indptr[rows + 1]
    nnz = int((hi - lo).sum())
    batch = np.full(nnz + 5, -1, dtype="float32")
    dense = np.full((len(rows) + 2, 6), -1, dtype="int32")
    batch_indices = np.full(nnz + 5, -1, dtype="int32")
    runs = run_selector(lo, hi)
    # Even multiple runs in a shared chunk should be copied as slices.
    if hasattr(run_selector, "indices"):
        monkeypatch.setattr(run_selector, "indices", None)
        monkeypatch.setattr(zarr_indexing.GridPartition, "__iter__", None)
    result = gather(
        [
            data.lazy.oindex[runs],
            indices.lazy.oindex[runs],
            x.lazy.oindex[run_selector(rows, rows + 1), :],
        ],
        out=[batch[2 : 2 + nnz], batch_indices[2 : 2 + nnz], dense[1 : 1 + len(rows)]],
    )

    assert_array_equal(
        batch[2 : 2 + nnz], np.concatenate([values[a:b] for a, b in zip(lo, hi, strict=True)])
    )
    assert_array_equal(dense[1 : 1 + len(rows)], np.asarray(x[:])[rows])
    assert (batch[:2] == -1).all(), "wrote outside its region"
    assert (batch[2 + nnz :] == -1).all(), "wrote outside its region"
    assert (dense[0] == -1).all(), "wrote outside its region"
    assert (dense[-1] == -1).all(), "wrote outside its region"
    assert result[0].base is batch, "returns the destinations given"
    assert_array_equal(
        batch_indices[2 : 2 + nnz],
        np.concatenate([columns[a:b] for a, b in zip(lo, hi, strict=True)]),
    )
    assert (batch_indices[:2] == -1).all()
    assert (batch_indices[2 + nnz :] == -1).all()
    assert result[1].base is batch_indices
    assert result[2].base is dense, "returns the destinations given"


def test_out_converts_to_the_destination_dtype() -> None:
    arr = make_array()
    destination = np.empty((3, 13), dtype="float64")
    gather([arr.lazy[2:5]], out=[destination])
    assert_array_equal(destination, DATA[2:5].astype("float64"))


@pytest.mark.parametrize(
    ("bad", "error", "match"),
    [
        (lambda: [np.empty((2, 13), "int32")], ValueError, "has shape"),
        (list, ValueError, "0 destinations for 1 views"),
        (lambda: [[0] * 3], TypeError, "not a NumPy array"),
        (lambda: [np.broadcast_to(np.zeros(13, "int32"), (3, 13))], ValueError, "read-only"),
    ],
)
def test_out_is_checked_before_reading(bad: Any, error: type[Exception], match: str) -> None:
    store = LoggingStore(store=MemoryStore())
    arr = make_array(store=store)
    store.counter.clear()
    with pytest.raises(error, match=match):
        gather([arr.lazy[2:5]], out=bad())
    assert store.counter["get"] == 0


def test_runs_on_both_axes(
    run_selector: Any,
) -> None:
    a = make_array(shards=(8, 8), compressors=None)
    runs = run_selector([8, 0, 7], [11, 3, 10])
    indices = np.r_[8:11, 0:3, 7:10]
    (actual,) = gather([a.lazy.oindex[runs, runs]])
    assert_array_equal(actual, DATA[np.ix_(indices, indices)])


def test_rejects_bare_view_and_custom_reader_before_io() -> None:
    store = LoggingStore(store=MemoryStore())
    arr = make_array(store=store)
    view: Any = arr.lazy[:3]
    custom = view.with_reader(zarr_indexing.numpy_reader)
    store.counter.clear()
    with pytest.raises(TypeError, match="sequence of views"):
        gather(view)
    bare: Any = arr
    with pytest.raises(TypeError, match="sequence of views"):
        gather(bare)
    with pytest.raises(TypeError, match="sequence of NumPy arrays"):
        gather([view], out=bare)
    with pytest.raises(TypeError, match="custom readers"):
        gather([view, custom])
    assert store.counter["get"] == 0


def test_fresh_basic_reader() -> None:
    # A worker unpickling a view also gets its own instance of BasicReader.
    view = make_array().lazy[:3].with_reader(zarr_indexing.BasicReader())
    assert_array_equal(gather([view])[0], DATA[:3])


@pytest.mark.parametrize("strides", [(0, 4), (4, 4), (8, 2)])
def test_self_overlapping_destination_before_io(strides: tuple[int, int]) -> None:
    store = LoggingStore(store=MemoryStore())
    arr = make_array(store)
    out = np.ndarray((3, 2), dtype="i4", buffer=bytearray(24), strides=strides)
    store.counter.clear()
    with pytest.raises(ValueError, match="overlapping elements"):
        gather([arr.lazy[:3, :2]], out=[out])
    assert store.counter["get"] == 0


def test_reversed_transposed_destination() -> None:
    out = np.empty((2, 6), dtype="i4").T[::-2]
    gather([make_array().lazy[:3, :2]], out=[out])
    assert_array_equal(out, DATA[:3, :2])


def test_overlapping_outputs() -> None:
    arr = make_array()
    out = np.empty_like(DATA)
    with pytest.raises(ValueError, match="overlaps"):
        gather([arr.lazy[:3], arr.lazy[3:6]], out=[out[:3], out[1:4]])
    gather([arr.lazy[:3], arr.lazy[3:6]], out=[out[:6:2], out[1:6:2]])
    assert_array_equal(out[:6], DATA[[0, 3, 1, 4, 2, 5]])


def test_independent_memory_maps(tmp_path: Path) -> None:
    store = LoggingStore(store=MemoryStore())
    a = make_array(store)
    path = tmp_path / "batch"
    batch = np.memmap(path, dtype="i4", mode="w+", shape=(12,))
    other = np.memmap(path, dtype="i4", mode="r+", offset=8, shape=(10,))
    views = [a.lazy[0, :4], a.lazy[1, :4]]
    store.counter.clear()
    with pytest.raises(ValueError, match="overlaps"):
        gather(views, out=[batch[:4], np.asarray(other[:4])[::-1]])
    with pytest.raises(ValueError, match="overlaps"):
        gather(views, out=[batch[:4], np.asarray(memoryview(other))[:4]])
    assert store.counter["get"] == 0

    gather(views, out=[batch[:4], other[2:6]])
    assert_array_equal(batch[:8], DATA[:2, :4].ravel())
    gather(views, out=[batch[:8:2], batch[1:8:2]])
    assert_array_equal(batch[:8].reshape(4, 2), DATA[:2, :4].T)


def test_disjoint_rows_skip_pairwise_checks(monkeypatch: pytest.MonkeyPatch) -> None:
    a = make_array()
    out = np.empty_like(DATA)
    rows = list(out[::-1])
    with monkeypatch.context() as patch:
        # Each contiguous row has its own byte range, even in reverse order.
        patch.setattr(np, "shares_memory", None)
        gather([a.lazy[i] for i in reversed(range(len(out)))], out=rows)
    assert_array_equal(out, DATA)


def test_nested_byte_ranges_check_nonadjacent_outputs() -> None:
    a = make_array()
    out = np.empty(9, dtype="i4")
    # The middle view fits in a gap of the first. The last overlaps the first.
    with pytest.raises(ValueError, match="overlaps"):
        gather([a.lazy[0, :5], a.lazy[0, :1], a.lazy[0, :1]], out=[out[::2], out[1:2], out[8:]])


@pytest.mark.parametrize("kind", ["BatchedCodecPipeline", "FusedCodecPipeline"])
async def test_concurrent_sources_share_budget(monkeypatch: pytest.MonkeyPatch, kind: str) -> None:
    import asyncio

    with zarr.config.set({"codec_pipeline.path": f"zarr.core.codec_pipeline.{kind}"}):
        a, b = make_array(), make_array()
    active = peak = 0
    stores: set[int] = set()
    started = asyncio.Event()
    real = MemoryStore.get

    async def get(self: MemoryStore, *args: Any, **kwargs: Any) -> Any:
        nonlocal active, peak
        stores.add(id(self))
        active += 1
        peak = max(active, peak)
        if len(stores) == 2:
            started.set()
        try:
            await asyncio.wait_for(started.wait(), timeout=5)
            return await real(self, *args, **kwargs)
        finally:
            active -= 1

    monkeypatch.setattr(MemoryStore, "get", get)
    limit = 4 if kind == "FusedCodecPipeline" else 2
    with zarr.config.set({"async.concurrency": limit, "codec_pipeline.max_workers": 2}):
        results = await gather_async([a.lazy[:], b.lazy[:]])
    assert len(stores) == 2
    assert peak == 2
    for result in results:
        assert_array_equal(result, DATA)


def test_reuses_general_partition(monkeypatch: pytest.MonkeyPatch) -> None:
    a = make_array()
    view = a.lazy.vindex[[0, 4, 2], [1, 0, 9]]
    monkeypatch.setattr(zarr_indexing.LazyArray, "parts", None)
    (actual,) = gather([view])
    assert_array_equal(actual, DATA[[0, 4, 2], [1, 0, 9]])


@pytest.mark.parametrize("pipeline", ["BatchedCodecPipeline", "FusedCodecPipeline"])
def test_sparse_shard_skips_inner_gaps(
    run_selector: Any, monkeypatch: pytest.MonkeyPatch, pipeline: str
) -> None:
    from zarr.codecs.sharding import ShardingCodec

    with zarr.config.set({"codec_pipeline.path": f"zarr.core.codec_pipeline.{pipeline}"}):
        arr = make_array(shards=(16, 16))
        loaded = []
        real = ShardingCodec._load_partial_shard_maybe

        async def spy(self: ShardingCodec, *args: Any, **kwargs: Any) -> Any:
            loaded.append(args[3])
            return await real(self, *args, **kwargs)

        monkeypatch.setattr(ShardingCodec, "_load_partial_shard_maybe", spy)
        first, last, repeated = gather(
            [arr.lazy[2:6, :2], arr.lazy[14:16, 10:12], arr.lazy[:3, :2]]
        )
        assert loaded == [{(0, 0), (1, 0), (3, 2)}]
        assert_array_equal(first, DATA[2:6, :2])
        assert_array_equal(last, DATA[14:16, 10:12])
        assert_array_equal(repeated, DATA[:3, :2])

        runs = run_selector([12, 1, 12], [13, 3, 13])
        (result,) = gather([arr.lazy.oindex[runs, runs]])
        assert loaded[-1] == {(0, 0), (0, 3), (3, 0), (3, 3)}
        idx = [12, 1, 2, 12]
        assert_array_equal(result, DATA[np.ix_(idx, idx)])


@pytest.mark.parametrize("shards", [None, (8,)])
def test_compressed_runs_with_missing_chunks(
    run_selector: Any, shards: tuple[int, ...] | None
) -> None:
    from zarr.codecs import BloscCodec

    arr = zarr.create_array(
        {},
        shape=(16,),
        chunks=(2,),
        shards=shards,
        dtype="i4",
        fill_value=7,
        compressors=BloscCodec(cname="lz4"),
    )
    arr[:2] = [1, 2]
    arr[6:8] = [3, 4]
    runs = run_selector([6, 1, 6, 12], [8, 6, 8, 14])
    out = np.empty(22, dtype="f8")[::2]
    gather([arr.lazy.oindex[runs]], out=[out])
    assert_array_equal(out, [3, 4, 2, 7, 7, 7, 7, 3, 4, 7, 7])
    strict = arr.with_config({"read_missing_chunks": False})
    with pytest.raises(ChunkNotFoundError):
        gather([strict.lazy.oindex[runs]])


@pytest.mark.parametrize("shards", [None, (8, 8)])
def test_custom_batch_decoder(
    monkeypatch: pytest.MonkeyPatch, shards: tuple[int, ...] | None
) -> None:
    from zarr.codecs import ZstdCodec

    arr = make_array(compressors=ZstdCodec(), shards=shards)
    decode = ZstdCodec.decode
    calls = []

    async def spy(self: ZstdCodec, batch: Any) -> Any:
        calls.append(1)
        return await decode(self, batch)

    monkeypatch.setattr(ZstdCodec, "decode", spy)
    (result,) = gather([arr.lazy[1:3, 1:3]])
    assert_array_equal(result, DATA[1:3, 1:3])
    assert len(calls) == 1

    assert_array_equal(arr[1:3, 1:3], DATA[1:3, 1:3])
    assert len(calls) == 2


def test_single_chunk_threads_bytes_metadata(monkeypatch: pytest.MonkeyPatch) -> None:
    """A compressor must see the spec produced by the serializer on both paths."""
    from dataclasses import replace

    from zarr.codecs import BytesCodec, ZstdCodec
    from zarr.core.codec_pipeline import BatchedCodecPipeline

    class Serializer(BytesCodec):
        def resolve_metadata(self, chunk_spec: Any) -> Any:
            return replace(chunk_spec, fill_value=-17)

    class Compressor(ZstdCodec):
        async def _decode_single(self, chunk_bytes: Any, chunk_spec: Any) -> Any:
            assert chunk_spec.fill_value == -17
            return await super()._decode_single(chunk_bytes, chunk_spec)

    arr = make_array(compressors=ZstdCodec())
    pipeline = BatchedCodecPipeline.from_codecs([Serializer(), Compressor()])
    monkeypatch.setattr(
        type(arr.async_array), "codec_pipeline", property(lambda self: pipeline), raising=False
    )
    assert_array_equal(arr[1:3, 1:3], DATA[1:3, 1:3])
    (result,) = gather([arr.lazy[1:3, 1:3]])
    assert_array_equal(result, DATA[1:3, 1:3])


def test_custom_pipeline_keeps_its_read_method(monkeypatch: pytest.MonkeyPatch) -> None:
    from zarr.codecs import BytesCodec
    from zarr.core.codec_pipeline import BatchedCodecPipeline

    calls = []

    class CustomPipeline(BatchedCodecPipeline):
        async def read(self, *args: Any, **kwargs: Any) -> Any:
            calls.append(1)
            return await super().read(*args, **kwargs)

    arr = make_array(compressors=None)
    pipeline = CustomPipeline.from_codecs([BytesCodec()])
    monkeypatch.setattr(
        type(arr.async_array), "codec_pipeline", property(lambda self: pipeline), raising=False
    )
    # Two disjoint selections in one chunk share one ordinary pipeline read.
    first, last = gather([arr.lazy[:1, :2], arr.lazy[3:4, :2]])
    assert_array_equal(first, DATA[:1, :2])
    assert_array_equal(last, DATA[3:4, :2])
    assert len(calls) == 1


def test_rectilinear_shards() -> None:
    data = np.arange(24)
    with zarr.config.set({"array.rectilinear_chunks": True}):
        arr = zarr.create_array({}, data=data, chunks=(2,), shards=[[4, 12, 8]])
    assert_array_equal(arr.lazy[23:10:-2].result(), data[23:10:-2])
    first, last = gather([arr.lazy[2:18], arr.lazy[23:10:-2]])
    assert_array_equal(first, data[2:18])
    assert_array_equal(last, data[23:10:-2])


def test_sparse_shard_avoids_bounding_allocation(monkeypatch: pytest.MonkeyPatch) -> None:
    from zarr.core.buffer import default_buffer_prototype

    arr = make_array(shards=(16, 16))
    cls = default_buffer_prototype().nd_buffer
    empty = cls.empty

    def checked(*args: Any, **kwargs: Any) -> Any:
        assert kwargs.get("shape") != (16, 13)
        return empty(*args, **kwargs)

    monkeypatch.setattr(cls, "empty", staticmethod(checked))
    first, last = gather([arr.lazy[:1, :1], arr.lazy[15:16, -1:]])
    assert_array_equal(first, DATA[:1, :1])
    assert_array_equal(last, DATA[15:16, -1:])


@pytest.mark.parametrize("pipeline", ["BatchedCodecPipeline", "FusedCodecPipeline"])
async def test_nested_shards_decode_each_requested_leaf_once(
    run_selector: Any, monkeypatch: pytest.MonkeyPatch, pipeline: str
) -> None:
    from zarr.codecs import BytesCodec, ShardingCodec, ZstdCodec

    leaf = ShardingCodec(chunk_shape=(2, 1), codecs=[BytesCodec(), ZstdCodec()])
    middle = ShardingCodec(chunk_shape=(4, 4), codecs=[leaf], index_location="start")
    with zarr.config.set({"codec_pipeline.path": f"zarr.core.codec_pipeline.{pipeline}"}):
        a = zarr.create_array(
            {}, data=DATA, chunks=(8, 8), shards=(16, 16), serializer=middle, compressors=None
        )
        calls = []
        decode = ZstdCodec._decode_sync

        def observe(*args: Any, **kwargs: Any) -> Any:
            calls.append(1)
            return decode(*args, **kwargs)

        monkeypatch.setattr(ZstdCodec, "_decode_sync", observe)
        runs = run_selector([3, 0, 3], [4, 1, 4])
        target = np.full((2, 6), -1)
        await gather_async(
            [a.lazy[0, :1], a.async_array.lazy[1].oindex[runs], a.lazy[-1, -1:]],
            out=[target[0, :1], target[1, ::2], target[0, -1:]],
        )
        assert_array_equal(target[0], [DATA[0, 0], -1, -1, -1, -1, DATA[-1, -1]])
        assert_array_equal(target[1], [DATA[1, 3], -1, DATA[1, 0], -1, DATA[1, 3], -1])
        # Rows 0 and 1 share a leaf in column 0. Only two other leaves are needed.
        assert len(calls) == 3

        calls.clear()
        assert_array_equal(a.oindex[1, np.array([3, 0, 3])], DATA[1, [3, 0, 3]])
        assert len(calls) == 2


def test_nested_missing_chunks_in_present_shard() -> None:
    from zarr.codecs import BytesCodec, ShardingCodec

    inner = ShardingCodec(chunk_shape=(1,), codecs=[BytesCodec()])
    a = zarr.create_array(
        {},
        shape=(16,),
        chunks=(4,),
        shards=(8,),
        dtype="i4",
        fill_value=7,
        serializer=inner,
        compressors=None,
    )
    a[0] = 1
    strict = a.with_config({"read_missing_chunks": False})
    first, second = gather([strict.lazy[:2], strict.lazy[6:8]])
    assert_array_equal(first, [1, 7])
    assert_array_equal(second, [7, 7])
    with pytest.raises(ChunkNotFoundError, match="c/1"):
        gather([strict.lazy[8:9]])


def test_sparse_missing_shard() -> None:
    a = zarr.create_array({}, shape=(16,), chunks=(2,), shards=(16,), dtype="i4", fill_value=7)
    for result in gather([a.lazy[:2], a.lazy[-2:]]):
        assert_array_equal(result, [7, 7])
    strict = a.with_config({"read_missing_chunks": False})
    with pytest.raises(ChunkNotFoundError, match="c/0"):
        gather([strict.lazy[:2], strict.lazy[-2:]])


async def test_store_cancelled_read_propagates(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    store = MemoryStore()
    a = zarr.create_array(store, data=np.arange(10), chunks=(2,))
    out = np.full(10, -42)
    original = store.get

    async def get(key: str, *args: Any, **kwargs: Any) -> Any:
        if key == "c/1":
            raise asyncio.CancelledError
        return await original(key, *args, **kwargs)

    monkeypatch.setattr(store, "get", get)
    with zarr.config.set({"async.concurrency": 1}), pytest.raises(asyncio.CancelledError):
        await gather_async([a.lazy[:]], out=[out])


@pytest.mark.parametrize("cancel", [True, False])
async def test_workers_stop_before_return(monkeypatch: pytest.MonkeyPatch, cancel: bool) -> None:
    import asyncio

    a = make_array()
    out = np.full_like(DATA, -1)
    active = 0
    started = asyncio.Event()
    release = asyncio.Event()

    async def get(*args: Any, **kwargs: Any) -> None:
        nonlocal active
        active += 1
        try:
            if active == 2:
                started.set()
                if not cancel:
                    raise OSError("read failed")
            await release.wait()
        finally:
            active -= 1

    monkeypatch.setattr(a.store, "get", get)
    with zarr.config.set({"async.concurrency": 2}):
        task = asyncio.create_task(gather_async([a.lazy[:]], out=[out]))
        try:
            await asyncio.wait_for(started.wait(), timeout=5)
            if cancel:
                task.cancel()
            with pytest.raises(asyncio.CancelledError if cancel else OSError):
                await asyncio.wait_for(task, timeout=5)
            assert active == 0
            assert np.all(out == -1)
        finally:
            release.set()


@pytest.mark.parametrize("large_first", [False, True])
@pytest.mark.parametrize("shards", [None, (8, 8)])
async def test_workers_reused_after_small_sources_finish(
    monkeypatch: pytest.MonkeyPatch, large_first: bool, shards: tuple[int, int] | None
) -> None:
    import asyncio

    store = MemoryStore()
    large = make_array(store=store, shards=shards)
    small = make_array()
    views = [large.lazy[:], small.lazy[:1]]
    expected = [DATA, DATA[:1]]
    if not large_first:
        views.reverse()
        expected.reverse()

    get = store.get
    available = asyncio.Event()
    active = peak = 0

    async def hold(*args: Any, **kwargs: Any) -> Any:
        nonlocal active, peak
        active += 1
        peak = max(active, peak)
        if active == 3:
            available.set()
        try:
            await asyncio.wait_for(available.wait(), timeout=3)
            return await get(*args, **kwargs)
        finally:
            active -= 1

    monkeypatch.setattr(store, "get", hold)
    with zarr.config.set({"async.concurrency": 3}):
        results = await gather_async(views)
    assert peak == 3
    for result, want in zip(results, expected, strict=True):
        assert_array_equal(result, want)


@pytest.mark.parametrize("periodic", [False, True])
async def test_shared_shard_decodes_use_idle_workers(
    monkeypatch: pytest.MonkeyPatch, periodic: bool
) -> None:
    import threading

    from zarr.codecs import ZstdCodec

    store = LoggingStore(store=MemoryStore())
    data = DATA.copy()
    if periodic:
        data[:, 4:8] = 0
        data[:, 12:] = 0
    source = zarr.create_array(
        store, data=data, chunks=(4, 4), shards=(20, 16), compressors=ZstdCodec()
    )
    small = make_array(compressors=None)
    store.counter.clear()
    lock = threading.Lock()
    ready = threading.Event()
    active = peak = calls = 0
    decode = ZstdCodec._decode_sync

    def observe(self: ZstdCodec, *args: Any, **kwargs: Any) -> Any:
        nonlocal active, peak, calls
        with lock:
            active += 1
            calls += 1
            peak = max(peak, active)
            if active == 2:
                ready.set()
        try:
            assert ready.wait(timeout=3)
            return decode(self, *args, **kwargs)
        finally:
            with lock:
                active -= 1

    monkeypatch.setattr(ZstdCodec, "_decode_sync", observe)
    with zarr.config.set({"async.concurrency": 2}):
        whole, other, repeated = await gather_async(
            [source.lazy[:], small.lazy[:1], source.lazy[:4]]
        )
    assert peak == 2
    assert calls == (10 if periodic else 20)
    assert store.counter["get"] == 1
    assert_array_equal(whole, data)
    assert_array_equal(other, DATA[:1])
    assert_array_equal(repeated, data[:4])


async def test_worker_count_limited_by_work(monkeypatch: pytest.MonkeyPatch) -> None:
    from zarr.core import codec_pipeline
    from zarr.core.common import concurrent_foreach

    batched_array = make_array()
    view = batched_array.lazy[:1, :1]
    limits = []

    async def record(items: Any, func: Any, limit: int) -> None:
        limits.append(limit)
        await concurrent_foreach(items, func, limit)

    monkeypatch.setattr(codec_pipeline, "concurrent_foreach", record)
    with zarr.config.set({"async.concurrency": None}):
        (result,) = await gather_async([view])
    assert_array_equal(result, DATA[:1, :1])
    assert limits == []  # One job runs inline.
    with zarr.config.set(
        {
            "codec_pipeline.path": "zarr.core.codec_pipeline.FusedCodecPipeline",
            "codec_pipeline.max_workers": 1,
            "async.concurrency": 4,
        }
    ):
        for shards in (None, (20, 16)):
            source = make_array(shards=shards)
            (result,) = await gather_async([source.lazy[:]])
            assert_array_equal(result, DATA)
        # One Fused view should not serialize the independent Batched source.
        results = await gather_async([source.lazy[:1], batched_array.lazy[:]])
        assert_array_equal(results[1], DATA)
    assert limits == [1, 1, 4]


@pytest.mark.parametrize("shards", [None, (8, 8)])
def test_logical_parts_can_differ_from_storage(
    run_selector: Any, shards: tuple[int, ...] | None
) -> None:
    a = make_array(shards=shards)
    runs = run_selector([8, 1, 8], [11, 6, 11])
    view = a.lazy.oindex[runs, 2:9]
    expected = DATA[np.r_[8:11, 1:6, 8:11], 2:9]
    for v in (view.with_parts((3, 5)), view.unpartitioned()):
        assert_array_equal(v.result(), expected)
        assert_array_equal(gather([v])[0], expected)


def test_gather_pickled_plan_reader() -> None:
    import pickle

    view = pickle.loads(pickle.dumps(make_array().lazy[:2]))
    assert_array_equal(gather([view])[0], DATA[:2])


def test_custom_plan_reader_is_not_bypassed() -> None:
    def custom(source: Any, plan: Any, out: Any) -> None:
        out[...] = source[:]

    store = LoggingStore(store=MemoryStore())
    view = make_array(store).lazy.with_reader(zarr_indexing.PlanReader(custom))
    store.counter.clear()
    with pytest.raises(TypeError, match="custom readers"):
        gather([view])
    assert store.counter["get"] == 0
    assert_array_equal(view.result(), DATA)


def test_gather_rejects_replaced_part_reader_before_io() -> None:
    from dataclasses import replace

    store = LoggingStore(store=MemoryStore())
    view = make_array(store).lazy
    assert isinstance(view.reader, zarr_indexing.PlanReader)
    custom = replace(view.reader, part_reader=zarr_indexing.numpy_reader)
    store.counter.clear()
    with pytest.raises(TypeError, match="custom readers"):
        gather([view.with_reader(custom)])
    assert store.counter["get"] == 0


def test_external_view_checks_dependency(monkeypatch: pytest.MonkeyPatch) -> None:
    view = zarr_indexing.LazyArray.from_zarr(make_array())
    monkeypatch.delattr(zarr_indexing, "PlanReader")
    with pytest.raises(ImportError, match="Upgrade zarr-indexing"):
        gather([view])


async def test_completed_shards_released_across_sources(monkeypatch: pytest.MonkeyPatch) -> None:
    import weakref

    from zarr.codecs import ShardingCodec

    arrays = [make_array(shards=(20, 16)) for _ in range(12)]
    refs: list[Any] = []
    load = ShardingCodec._load_full_shard_maybe

    async def observe(self: ShardingCodec, *args: Any, **kwargs: Any) -> Any:
        shard = await load(self, *args, **kwargs)
        refs.append(weakref.ref(shard))
        # Allow in-flight decodes and the next window, independent of source count.
        assert sum(ref() is not None for ref in refs) <= 4
        return shard

    monkeypatch.setattr(ShardingCodec, "_load_full_shard_maybe", observe)
    with zarr.config.set({"async.concurrency": 2}):
        results = await gather_async([a.lazy[:] for a in arrays])
    assert len(refs) == len(arrays)
    for result in results:
        assert_array_equal(result, DATA)


async def test_mixed_failure_stops_other_pipeline(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    with zarr.config.set({"codec_pipeline.path": "zarr.core.codec_pipeline.FusedCodecPipeline"}):
        fused = make_array(compressors=None)
    other = make_array(compressors=None)
    ready = asyncio.Event()
    calls = 0
    get = MemoryStore.get

    async def hold(self: MemoryStore, *args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        if self is other.store:
            ready.set()
            raise RuntimeError("store failure")
        calls += 1
        await ready.wait()
        return await get(self, *args, **kwargs)

    monkeypatch.setattr(MemoryStore, "get", hold)
    with zarr.config.set({"async.concurrency": 2, "codec_pipeline.max_workers": 1}):
        with pytest.raises(RuntimeError, match="store failure"):
            await gather_async([fused.lazy, other.lazy])
    assert calls == 1


async def test_busy_fused_worker_does_not_block_other_pipeline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    with zarr.config.set({"codec_pipeline.path": "zarr.core.codec_pipeline.FusedCodecPipeline"}):
        fused = make_array(compressors=None)
    other = make_array(compressors=None)
    ready = asyncio.Event()
    calls = 0
    get = MemoryStore.get

    async def hold(self: MemoryStore, *args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        if self is fused.store:
            await asyncio.wait_for(ready.wait(), timeout=3)
        else:
            calls += 1
            if calls == other.nchunks:
                ready.set()
        return await get(self, *args, **kwargs)

    monkeypatch.setattr(MemoryStore, "get", hold)
    with zarr.config.set({"async.concurrency": 4, "codec_pipeline.max_workers": 1}):
        results = await gather_async([fused.lazy[:], other.lazy[:]])
    for result in results:
        assert_array_equal(result, DATA)


@pytest.mark.parametrize("pipeline", ["BatchedCodecPipeline", "FusedCodecPipeline"])
async def test_one_worker_decodes_one_shard_batch(
    monkeypatch: pytest.MonkeyPatch, pipeline: str
) -> None:
    import asyncio

    from zarr.codecs import ZstdCodec

    data = np.arange(1, 33)
    to_thread = asyncio.to_thread
    submissions = 0

    async def observe(*args: Any, **kwargs: Any) -> Any:
        nonlocal submissions
        submissions += 1
        return await to_thread(*args, **kwargs)

    with zarr.config.set(
        {
            "codec_pipeline.path": f"zarr.core.codec_pipeline.{pipeline}",
            "codec_pipeline.max_workers": 1,
            "async.concurrency": None if pipeline == "FusedCodecPipeline" else 1,
        }
    ):
        a = zarr.create_array(
            {}, data=data, chunks=(1,), shards=data.shape, compressors=ZstdCodec()
        )
        monkeypatch.setattr(asyncio, "to_thread", observe)
        assert_array_equal(await a.async_array.getitem(slice(None)), data)
        assert submissions == 1
        submissions = 0
        (result,) = await gather_async([a.lazy[:]])
    assert_array_equal(result, data)
    assert submissions == 1


@pytest.mark.parametrize("chunks", [(4, 5), (2, 3)])
def test_intervals_with_broadcast_axis(run_selector: Any, chunks: tuple[int, int]) -> None:
    from zarr_indexing import DimensionMap, IndexDomain, IndexTransform

    a = zarr.create_array({}, data=np.arange(20).reshape(4, 5), chunks=chunks)
    transform = IndexTransform(
        IndexDomain.from_shape((3, 5)), (DimensionMap(0, 0, 0), DimensionMap(1))
    ).oindex[:, run_selector([0, 3], [2, 5])]
    view = a.lazy[transform]
    expected = np.tile([0, 1, 3, 4], (3, 1))
    assert_array_equal(view.result(), expected)
    assert_array_equal(gather([view])[0], expected)


@pytest.mark.parametrize("kind", ["BatchedCodecPipeline", "FusedCodecPipeline"])
@pytest.mark.parametrize("shards", [None, (8, 8)])
async def test_gather_completes_each_destination(kind: str, shards: tuple[int, int] | None) -> None:
    with zarr.config.set({"codec_pipeline.path": f"zarr.core.codec_pipeline.{kind}"}):
        a = make_array(shards=shards, compressors=None)
        b = make_array(shards=shards, compressors=None)
        out = [np.full_like(DATA[:5], -1) for _ in range(3)]
        await gather_async([a.lazy[:5], b.lazy[:5], a.lazy[:5]], out=out)
        for dest in out:
            assert_array_equal(dest, DATA[:5])


@pytest.mark.parametrize("cancel", [True, False])
async def test_pipeline_group_propagates_worker_failure(
    monkeypatch: pytest.MonkeyPatch, cancel: bool
) -> None:
    import asyncio

    a, b = make_array(), make_array()
    started = asyncio.Event()
    drained = asyncio.Event()

    async def hold(*args: Any, **kwargs: Any) -> None:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            drained.set()

    async def fail(*args: Any, **kwargs: Any) -> None:
        await started.wait()
        if cancel:
            raise asyncio.CancelledError
        raise OSError("group failed")

    monkeypatch.setattr(a.store, "get", hold)
    monkeypatch.setattr(b.store, "get", fail)
    with (
        zarr.config.set({"async.concurrency": 2}),
        pytest.raises(asyncio.CancelledError if cancel else OSError),
    ):
        await asyncio.wait_for(gather_async([a.lazy[:1], b.lazy[:1]]), timeout=5)
    assert drained.is_set()


async def test_gather_respects_custom_read(monkeypatch: pytest.MonkeyPatch) -> None:
    from zarr.core.codec_pipeline import BatchedCodecPipeline

    class CustomPipeline(BatchedCodecPipeline):
        async def read(self, *args: Any, **kwargs: Any) -> Any:
            result = await super().read(*args, **kwargs)
            args[1].as_numpy_array()[:] += 10
            return result

    monkeypatch.setitem(zarr.registry._pipeline_registry, "custom", CustomPipeline)
    with zarr.config.set({"codec_pipeline.path": "custom"}):
        a = make_array(compressors=None)
    b = make_array(compressors=None)
    first, other, last = await gather_async([a.lazy[:2], b.lazy[:1], a.lazy[-3:]])
    assert_array_equal(first, DATA[:2] + 10)
    assert_array_equal(other, DATA[:1])
    assert_array_equal(last, DATA[-3:] + 10)


async def test_cancel_many_single_chunk_sources(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    a = make_array(compressors=None)
    views = [a.with_config({"read_missing_chunks": True}).lazy[:1, :1] for _ in range(1024)]
    get = a.store.get
    calls = 0

    async def record(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        if calls == 1:
            asyncio.get_running_loop().call_soon(task.cancel)
        return await get(*args, **kwargs)

    monkeypatch.setattr(a.store, "get", record)
    with zarr.config.set({"async.concurrency": 2}):
        task = asyncio.create_task(gather_async(views))
        with pytest.raises(asyncio.CancelledError):
            await task
    assert 0 < calls < len(views)
