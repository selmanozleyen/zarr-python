"""Tests for the experimental `zarr.experimental.gather`."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import zarr
from zarr.errors import ChunkNotFoundError
from zarr.experimental import gather, gather_async
from zarr.storage import LoggingStore, MemoryStore

if TYPE_CHECKING:
    from zarr.types import AnyArray

pytest.importorskip("zarr_indexing", minversion="0.3.0")

pytestmark = pytest.mark.filterwarnings(
    "ignore::zarr.core.dtype.common.UnstableSpecificationWarning"
)

DATA = np.arange(17 * 13, dtype="int32").reshape(17, 13)


def make_array(store: Any = None, **kwargs: Any) -> AnyArray:
    arr = zarr.create_array(
        store if store is not None else {}, shape=DATA.shape, chunks=(4, 4), dtype="int32", **kwargs
    )
    arr[:] = DATA
    return arr


def test_several_arrays() -> None:
    a = make_array()
    b = make_array(shards=(8, 8))
    got = gather([a.lazy[1:5], b.lazy.oindex[[16, 2], :], a.lazy[::-4, 3]])
    assert_array_equal(got[0], DATA[1:5])
    assert_array_equal(got[1], DATA[[16, 2]])
    assert_array_equal(got[2], DATA[::-4, 3])


def test_missing_chunks() -> None:
    arr = zarr.create_array({}, shape=(8,), chunks=(4,), dtype="int32", fill_value=7)
    arr[:4] = 1
    assert_array_equal(gather([arr.lazy[2:6]])[0], [1, 1, 7, 7])
    strict = arr.with_config({"read_missing_chunks": False})
    with pytest.raises(ChunkNotFoundError, match="c/1"):
        gather([strict.lazy[2:6]])


def test_integer_axis_with_repeated_runs() -> None:
    a = make_array(shards=(8, 8))
    runs = np.array([7, 8, 9, 10, 0, 1, 2, 7, 8, 9, 10])
    row, col = gather([a.lazy.oindex[2, runs], a.lazy.oindex[runs, 1]])
    idx = np.r_[7:11, 0:3, 7:11]
    assert_array_equal(row, DATA[2, idx])
    assert_array_equal(col, DATA[idx, 1])


def test_zarr_v2_fortran_order() -> None:
    arr = zarr.create_array(
        {}, shape=DATA.shape, chunks=(4, 4), dtype="int32", zarr_format=2, order="F"
    )
    arr[:] = DATA
    left, right = gather([arr.lazy[1:15:3, ::-2], arr.lazy[4:9, :5]])
    assert_array_equal(left, DATA[1:15:3, ::-2])
    assert_array_equal(right, DATA[4:9, :5])


def test_empty_and_scalar_views() -> None:
    arr = make_array()
    empty, scalar, row = gather([arr.lazy[3:3], arr.lazy[4, 5], arr.lazy[4]])
    assert_array_equal(row, DATA[4])
    assert empty.shape == (0, 13)
    assert scalar.shape == ()
    assert scalar == DATA[4, 5]


async def test_gather_mixed_views() -> None:
    arr = make_array()
    views = (arr.lazy[0:2], arr.async_array.lazy[2:4])
    for first, second in (gather(views), await gather_async(views)):
        assert_array_equal(first, DATA[:2])
        assert_array_equal(second, DATA[2:4])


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
    assert_array_equal(x, DATA[:3, :4])
    assert_array_equal(y, DATA[1:4, :4])


async def test_async_indexed_view() -> None:
    a = make_array(shards=(8, 8)).async_array
    runs = np.array([8, 9, 1, 2, 3, 8, 9])
    view = a.lazy.oindex[runs, :][:, ::-2]
    expected = DATA[np.r_[8:10, 1:4, 8:10], ::-2]
    assert_array_equal(await view.result(), expected)
    actual, other = await gather_async([view, a.lazy[1:3]])
    assert_array_equal(other, DATA[1:3])
    assert_array_equal(actual, expected)


def test_gather_csr_rows() -> None:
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
    runs = np.concatenate([np.arange(i, j) for i, j in zip(lo, hi, strict=True)])
    batch, batch_indices, dense, extra, extra_indices, extra_dense = gather(
        [
            data.lazy.oindex[runs],
            indices.lazy.oindex[runs],
            x.lazy.oindex[rows, :],
            data.lazy[:5],
            indices.lazy[:5],
            x.lazy[:2],
        ]
    )
    assert_array_equal(extra, values[:5])
    assert_array_equal(extra_indices, columns[:5])
    assert_array_equal(extra_dense, np.arange(12).reshape(2, 6))
    assert_array_equal(batch, values[runs])
    assert_array_equal(batch_indices, columns[runs])
    assert_array_equal(dense, np.arange(240).reshape(40, 6)[rows])


def test_runs_on_both_axes() -> None:
    a = make_array(shards=(8, 8), compressors=None)
    runs = np.array([8, 9, 10, 0, 1, 2, 7, 8, 9])
    indices = np.r_[8:11, 0:3, 7:10]
    actual, other = gather([a.lazy.oindex[runs, runs], a.lazy[:2, :3]])
    assert_array_equal(other, DATA[:2, :3])
    assert_array_equal(actual, DATA[np.ix_(indices, indices)])


def test_rejects_invalid_views_before_io() -> None:
    store = LoggingStore(store=MemoryStore())
    arr = make_array(store=store)
    view: Any = arr.lazy[:3]
    store.counter.clear()
    with pytest.raises(TypeError, match="sequence of views"):
        gather(view)
    bare: Any = arr
    with pytest.raises(TypeError, match="sequence of views"):
        gather(bare)
    with pytest.raises(TypeError, match="sequence of lazy views"):
        gather([view, bare])
    assert store.counter["get"] == 0


@pytest.mark.parametrize("registered", [False, True])
def test_gather_without_statuses(registered: bool) -> None:
    from zarr.registry import register_read_many

    arr = make_array()
    original = arr.async_array.codec_pipeline
    calls = []

    class External:
        async def read(self, *args: Any, **kwargs: Any) -> None:
            calls.append("one")
            await original.read(*args, **kwargs)

        async def read_many(self, requests: Any) -> None:
            calls.append("many")
            for batch, out, axes in requests:
                await original.read(batch, out, drop_axes=axes)

    if registered:
        register_read_many(External)
    object.__setattr__(arr.async_array, "codec_pipeline", External())
    first, second = gather([arr.lazy[3, ::-1], arr.lazy[1:4]])
    assert_array_equal(first, DATA[3, ::-1])
    assert_array_equal(second, DATA[1:4])
    assert calls == (["many"] if registered else ["one", "one"])

    strict = make_array(config={"read_missing_chunks": False})
    object.__setattr__(strict.async_array, "codec_pipeline", External())
    for count in (1, 2):
        with pytest.raises(NotImplementedError, match="requires a codec pipeline"):
            gather([strict.lazy[1:4]] * count)


def test_read_many_called_once_per_array(monkeypatch: pytest.MonkeyPatch) -> None:
    from zarr.core.codec_pipeline import BatchedCodecPipeline, FusedCodecPipeline

    left, right = make_array(), make_array()
    pipeline = left.async_array.codec_pipeline
    assert isinstance(pipeline, BatchedCodecPipeline | FusedCodecPipeline)
    original = type(pipeline).read_many
    calls = []

    async def record(self: Any, requests: Any) -> Any:
        calls.append(len(requests))
        return await original(self, requests)

    monkeypatch.setattr(type(pipeline), "read_many", record)
    views = [left.lazy[3:7], right.lazy[1:3], left.lazy[3, ::-1], right.lazy[1, 2]]
    for result, expected in zip(
        gather(views), (DATA[3:7], DATA[1:3], DATA[3, ::-1], DATA[1, 2]), strict=True
    ):
        assert_array_equal(result, expected)
    assert calls == [2, 2]


def test_missing_in_later_request() -> None:
    arr = zarr.create_array(
        {}, shape=(12,), chunks=(4,), dtype="i4", config={"read_missing_chunks": False}
    )
    arr[:4] = np.arange(4)
    with pytest.raises(ChunkNotFoundError, match="c/2"):
        gather([arr.lazy[:4], arr.lazy[8:]])


@pytest.mark.parametrize("kind", ["Batched", "Fused"])
@pytest.mark.parametrize("shards", [None, (16, 16)])
def test_shared_chunk_reads(
    kind: str, shards: tuple[int, int] | None, monkeypatch: pytest.MonkeyPatch
) -> None:
    with zarr.config.set({"codec_pipeline.path": f"zarr.core.codec_pipeline.{kind}CodecPipeline"}):
        a = make_array(shards=shards)
    store: Any = a.store
    fetch, fetch_sync = store.get, store.get_sync
    sizes = []

    async def record(*args: Any, **kwargs: Any) -> Any:
        value = await fetch(*args, **kwargs)
        sizes.append(len(value) if value is not None else 0)
        return value

    def record_sync(*args: Any, **kwargs: Any) -> Any:
        value = fetch_sync(*args, **kwargs)
        sizes.append(len(value) if value is not None else 0)
        return value

    monkeypatch.setattr(a.store, "get", record)
    monkeypatch.setattr(a.store, "get_sync", record_sync)
    first = a.lazy[:3, :4]
    first.result()
    once = sorted(sizes)
    assert once
    sizes.clear()
    second = first if shards else a.lazy[1:4, 2:4]
    left, right = gather([first, second])
    assert sorted(sizes) == once
    assert_array_equal(left, DATA[:3, :4])
    assert_array_equal(right, DATA[:3, :4] if shards else DATA[1:4, 2:4])

    if shards:
        # Distinct sparse crops must retain the codec's partial IO.
        last = a.lazy[12:14, 8:11]
        sizes.clear()
        last.result()
        separate = sorted(once + sizes)
        sizes.clear()
        left, right = gather([first, last])
        assert sorted(sizes) == separate
        assert_array_equal(right, DATA[12:14, 8:11])


@pytest.mark.parametrize("kind", ["Batched", "Fused"])
def test_mixed_placements(kind: str) -> None:
    with zarr.config.set({"codec_pipeline.path": f"zarr.core.codec_pipeline.{kind}CodecPipeline"}):
        a = make_array()
    views = [
        a.lazy[3, ::-2],
        a.lazy.oindex[[3, 0, 3], 2],
        a.lazy.vindex[[2, 0], [1, 2]],
        a.lazy[0, 0],
        a.lazy[:0],
    ]
    expected = [DATA[3, ::-2], DATA[[3, 0, 3], 2], DATA[[2, 0], [1, 2]], DATA[0, 0], DATA[:0]]
    for result, want in zip(gather(views), expected, strict=True):
        assert_array_equal(result, want)


def test_pipeline_subclass_keeps_read_override() -> None:
    from zarr.core.codec_pipeline import BatchedCodecPipeline

    calls = []

    class Custom(BatchedCodecPipeline):
        async def read(self, *args: Any, **kwargs: Any) -> Any:
            calls.append(1)
            return await super().read(*args, **kwargs)

    arr = make_array()
    assert arr.metadata.zarr_format == 3
    pipeline = Custom.from_codecs(arr.metadata.codecs)
    object.__setattr__(arr.async_array, "codec_pipeline", pipeline)
    gather([arr.lazy[:2], arr.lazy[1:4]])
    assert len(calls) == 2


@pytest.mark.parametrize("kind", ["Batched", "Fused"])
@pytest.mark.parametrize("shards", [None, (128,)])
@pytest.mark.parametrize("async_only", [True, False])
def test_overlapping_row_spans(
    kind: str, shards: tuple[int, ...] | None, async_only: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    data = np.arange(128, dtype=np.int32)
    with zarr.config.set({"codec_pipeline.path": f"zarr.core.codec_pipeline.{kind}CodecPipeline"}):
        a = zarr.create_array({}, data=data, chunks=(32,), shards=shards, compressors=None)
    store: Any = a.store
    if async_only:
        monkeypatch.setattr(store, "_supports_sync_io", False, raising=False)
    reads = []
    get, get_sync = store.get, store.get_sync

    async def record(*args: Any, **kwargs: Any) -> Any:
        reads.append((args, kwargs))
        return await get(*args, **kwargs)

    def record_sync(*args: Any, **kwargs: Any) -> Any:
        reads.append((args, kwargs))
        return get_sync(*args, **kwargs)

    monkeypatch.setattr(store, "get", record)
    monkeypatch.setattr(store, "get_sync", record_sync)
    a[2:29]
    combined = len(reads)
    reads.clear()
    keys = [slice(11, 24), slice(2, 15), slice(23, 29), slice(7, 18)]
    values = gather([a.lazy[k] for k in keys])
    assert len(reads) == combined > 0
    for value, key in zip(values, keys, strict=True):
        assert_array_equal(value, data[key])


def test_gather_resized_source() -> None:
    a = make_array()
    views = [a.lazy[:1], a.lazy[:0]]
    a.resize((3, 13))
    with pytest.raises(ValueError, match="resized"):
        gather(views)


async def test_gather_resize_between_sources(monkeypatch: pytest.MonkeyPatch) -> None:
    first = zarr.create_array({}, shape=(1,), dtype="i4").async_array
    second = zarr.create_array({}, shape=(2,), dtype="i4").async_array
    views = [first.lazy[:], second.lazy[:1], second.lazy[1:]]
    get = first.store.get

    async def resize_then_get(*args: Any, **kwargs: Any) -> Any:
        await second.resize((4,))
        return await get(*args, **kwargs)

    monkeypatch.setattr(first.store, "_supports_sync_io", False, raising=False)
    monkeypatch.setattr(first.store, "get", resize_then_get)
    with pytest.raises(ValueError, match="resized"):
        await gather_async(views)
