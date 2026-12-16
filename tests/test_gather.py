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
from zarr.abc.codec import CodecPipeline
from zarr.errors import ChunkNotFoundError, LazyIndexingDisabledError
from zarr.experimental import gather
from zarr.storage import LoggingStore, MemoryStore
from zarr.testing.strategies import rectilinear_arrays, sharded_arrays, simple_arrays

if TYPE_CHECKING:
    from collections.abc import Iterator

    from zarr.types import AnyArray

zarr_indexing = pytest.importorskip("zarr_indexing")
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


@pytest.fixture(autouse=True)
def lazy_enabled() -> Iterator[None]:
    with zarr.config.set({"experimental_lazy_indexing": True}):
        yield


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
        assert_array_equal(got, view.result())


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


def test_pipeline_gets_each_chunk_once_with_all_its_reads(monkeypatch: pytest.MonkeyPatch) -> None:
    arr = make_array()
    calls: list[list[Any]] = []
    real = CodecPipeline._read_gather_chunks

    async def spy(self: CodecPipeline, requests: Any) -> Any:
        requests = list(requests)
        calls.append(requests)
        return await real(self, requests)

    monkeypatch.setattr(CodecPipeline, "_read_gather_chunks", spy)
    gather([arr.lazy[0:4, 0:8], arr.lazy[2:4, 4:8]])
    (requests,) = calls
    keys = [str(byte_getter) for byte_getter, _, _ in requests]
    assert len(keys) == len(set(keys)) == 2
    assert sorted(len(reads) for _, _, reads in requests) == [1, 2]


def test_missing_chunks() -> None:
    arr = zarr.create_array({}, shape=(8,), chunks=(4,), dtype="int32", fill_value=7)
    arr[:4] = 1
    assert_array_equal(gather([arr.lazy[2:6]])[0], [1, 1, 7, 7])
    strict = arr.with_config({"read_missing_chunks": False})
    with pytest.raises(ChunkNotFoundError, match="c/1"):
        gather([strict.lazy[2:6]])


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


def test_flag_off_raises() -> None:
    view = make_array().lazy[0:2]
    with zarr.config.set({"experimental_lazy_indexing": False}):
        with pytest.raises(LazyIndexingDisabledError, match="gather"):
            gather([view])


def test_rejects_views_of_other_arrays() -> None:
    with pytest.raises(TypeError, match="zarr arrays"):
        gather([zarr_indexing.LazyArray.from_numpy(DATA)[0:2]])


@pytest.mark.parametrize("shards", [None, (8, 8)])
def test_fused_pipeline(shards: tuple[int, ...] | None) -> None:
    with zarr.config.set({"codec_pipeline.path": "zarr.core.codec_pipeline.FusedCodecPipeline"}):
        arr = make_array(shards=shards)
        got = gather([arr.lazy[2:10, 1:9], arr.lazy.vindex[[0, 16], [12, 3]]])
    assert_array_equal(got[0], DATA[2:10, 1:9])
    assert_array_equal(got[1], DATA[[0, 16], [12, 3]])


def test_intervals_reach_the_hook_as_runs(monkeypatch: pytest.MonkeyPatch) -> None:
    import zarr_indexing.intervals

    # Intervals ships in the next zarr-indexing release; mypy checks the released one.
    from zarr_indexing import Intervals, IntervalSet  # type: ignore[attr-defined,unused-ignore]

    arr = zarr.create_array({}, shape=(64, 3), chunks=(4, 3), shards=(16, 3), dtype="int32")
    arr[:] = np.arange(192).reshape(64, 3)
    lo, hi = np.array([30, 2, 17, 50]), np.array([34, 9, 19, 63])
    seen: list[Any] = []
    real = CodecPipeline.read_gather

    async def spy(self: CodecPipeline, array: Any, reads: Any) -> None:
        seen.extend(read.partition.sets for read in reads)
        # Nothing may list the selection per element, here or in the default's lowering
        # of the planner's tables (a chunk with several runs lists its own pieces).
        monkeypatch.setattr(zarr_indexing.intervals.Intervals, "indices", None)
        await real(self, array, reads)

    monkeypatch.setattr(CodecPipeline, "read_gather", spy)
    (got,) = gather([arr.lazy.oindex[Intervals(lo, hi), :]])
    assert_array_equal(got, arr[np.r_[30:34, 2:9, 17:19, 50:63]])
    ((rows, _),) = seen
    assert isinstance(rows, IntervalSet)
    assert rows.extent.sum() == (hi - lo).sum()
    assert len(rows.extent) < (hi - lo).sum()


def test_out_fills_regions_of_one_batch_buffer() -> None:
    """Destinations can be regions of one larger buffer, as a data loader's batch is.

    The CSR case: `data` and `indices` read as runs of nonzeros, and a dense array read
    as runs of rows, each into its own part of preallocated buffers.
    """
    # Intervals ships in the next zarr-indexing release; mypy checks the released one.
    from zarr_indexing import Intervals  # type: ignore[attr-defined,unused-ignore]

    rng = np.random.default_rng()
    nnz_per_row = rng.integers(0, 5, size=40)
    indptr = np.concatenate([[0], np.cumsum(nnz_per_row)])
    values = rng.random(int(indptr[-1])).astype("float32")
    data = zarr.create_array({}, shape=values.shape, chunks=(8,), shards=(32,), dtype="float32")
    data[:] = values
    x = zarr.create_array({}, shape=(40, 6), chunks=(4, 6), dtype="int32")
    x[:] = np.arange(240, dtype="int32").reshape(40, 6)

    rows = np.sort(rng.choice(40, size=12, replace=False))
    lo, hi = indptr[rows], indptr[rows + 1]
    nnz = int((hi - lo).sum())
    batch = np.full(nnz + 5, -1, dtype="float32")
    dense = np.full((len(rows) + 2, 6), -1, dtype="int32")
    result = gather(
        [data.lazy.oindex[Intervals(lo, hi)], x.lazy.oindex[Intervals(rows, rows + 1), :]],
        out=[batch[2 : 2 + nnz], dense[1 : 1 + len(rows)]],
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
    assert result[1].base is dense, "returns the destinations given"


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
    arr = make_array()
    with pytest.raises(error, match=match):
        gather([arr.lazy[2:5]], out=bad())
