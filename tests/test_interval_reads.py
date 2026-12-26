"""Interval reads share the native orthogonal indexer and codec pipeline."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import zarr

zi = pytest.importorskip("zarr_indexing")
if not hasattr(zi, "Intervals"):
    pytest.skip("requires zarr-indexing with Intervals", allow_module_level=True)


@pytest.mark.parametrize("pipeline", ["Batched", "Fused"])
@pytest.mark.parametrize("shards", [None, (16, 16)])
async def test_interval_read_path(
    monkeypatch: pytest.MonkeyPatch, pipeline: str, shards: tuple[int, int] | None
) -> None:
    data = np.arange(32 * 29).reshape(32, 29)
    with zarr.config.set(
        {"codec_pipeline.path": f"zarr.core.codec_pipeline.{pipeline}CodecPipeline"}
    ):
        a = zarr.create_array({}, data=data, chunks=(8, 8), shards=shards)
    runs = zi.Intervals([0, 2, 11, 26, 2], [4, 6, 20, 28, 5])
    indices = runs.indices()
    codec = a.async_array.codec_pipeline
    original = type(codec).read
    batches = []

    async def record(self: Any, batch: Any, *args: Any, **kwargs: Any) -> Any:
        if self is codec:
            batches.append(tuple(str(item[0]) for item in batch))
        return await original(self, batch, *args, **kwargs)

    monkeypatch.setattr(type(codec), "read", record)

    def fail(*args: Any) -> Any:
        raise AssertionError("expanded the full interval selector")

    monkeypatch.setattr(zi.Intervals, "indices", fail)
    for step in (-1, 2):
        view = a.lazy[::step, :].oindex[zi.Intervals([1], [15]), 2]
        assert_array_equal(view.result(), data[::step, 2][1:15])

    for key, expected in [
        ((runs, runs), data[np.ix_(indices, indices)]),
        ((runs, 1), data[indices, 1]),
        ((slice(1, 9, 2), runs), data[1:9:2, indices]),
        ((runs, [2, 6, 9, 2]), data[np.ix_(indices, [2, 6, 9, 2])]),
    ]:
        batches.clear()
        assert_array_equal(a.oindex[key], expected)
        assert_array_equal(a.lazy.oindex[key].result(), expected)
        assert_array_equal(await a.async_array.oindex.getitem(key), expected)
        assert_array_equal(await a.async_array.lazy.oindex[key].result(), expected)
        assert len(batches) == 4
        assert len(set(batches)) == 1
        assert len(set(batches[0])) == len(batches[0])


def test_interval_boundaries() -> None:
    x = np.arange(21)
    a = zarr.create_array({}, data=x, chunks=(5,))
    for runs in (zi.Intervals([], []), zi.Intervals([3], [4]), zi.Intervals([3], [20])):
        assert_array_equal(a.oindex[runs], x[runs.indices()])
        assert_array_equal(a.lazy.oindex[runs].result(), x[runs.indices()])
    runs = zi.Intervals([1, 4], [4, 7])
    assert_array_equal(a.lazy[3:].oindex[runs].result(), x[3:][runs.indices()])
    for invalid in [zi.Intervals([-2], [1]), zi.Intervals([3], [22])]:
        with pytest.raises(IndexError):
            a.oindex[invalid]
    with pytest.raises(IndexError):
        a.oindex[runs] = 0
    assert_array_equal(a[:], x)


def test_interval_rectilinear_grid() -> None:
    x = np.arange(64)
    with zarr.config.set({"array.rectilinear_chunks": True}):
        a = zarr.create_array({}, data=x, chunks=[[5, 12, 30, 17]])
        runs = zi.Intervals([62, 2, 1, 16], [64, 9, 7, 48])
        assert_array_equal(a.oindex[runs], x[runs.indices()])
        assert_array_equal(a.lazy.oindex[runs].result(), x[runs.indices()])


def test_interval_and_dropped_axis_keep_slices() -> None:
    from zarr.core.indexing import OrthogonalIndexer

    a = zarr.create_array({}, shape=(2, 1_000_000), chunks=(1, 10_000), dtype="u1")
    runs = zi.Intervals([0], [1_000_000])
    indexer = OrthogonalIndexer((1, runs), a.shape, a.async_array._chunk_grid, for_read=True)
    assert indexer.drop_axes == (0,)
    for projection in indexer:
        assert all(isinstance(sel, slice) for sel in projection.chunk_selection)


def test_interval_exclusive_end_above_intp(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: Any) -> None:
        raise AssertionError("expanded intervals at the intp boundary")

    monkeypatch.setattr(zi.Intervals, "indices", fail)
    a = zarr.create_array({}, shape=(int(np.iinfo(np.intp).max) + 1,), chunks=(8,), dtype="i4")
    a[-4:] = np.arange(1, 5, dtype="i4")
    tail = a.lazy[-4:]
    assert_array_equal(tail.oindex[zi.Intervals([0], [4])].result(), [1, 2, 3, 4])
    assert_array_equal(tail.oindex[zi.Intervals([0, 3], [2, 4])].result(), [1, 2, 4])


@pytest.mark.parametrize("kind", ["Batched", "Fused"])
def test_shifted_interval_axes(kind: str) -> None:
    data = np.arange(20 * 16).reshape(20, 16)
    with zarr.config.set({"codec_pipeline.path": f"zarr.core.codec_pipeline.{kind}CodecPipeline"}):
        a = zarr.create_array({}, data=data, chunks=(4, 4), shards=(8, 8))
    runs = zi.Intervals([5, 0, 5], [8, 4, 7])
    view = a.lazy[3:17, 2:14]
    positions = runs.indices()
    expected = data[3:17, 2:14]
    assert_array_equal(view.oindex[runs, runs].result(), expected[np.ix_(positions, positions)])
    assert_array_equal(view.oindex[2, runs].result(), expected[2, positions])
    assert_array_equal(view.oindex[runs, 2].result(), expected[positions, 2])


def test_empty_selection_defers_interval_partition(monkeypatch: pytest.MonkeyPatch) -> None:
    def fail(*args: Any) -> None:
        raise AssertionError("partitioned runs for an empty selection")

    monkeypatch.setattr(zi.ChunkPlan, "partition", fail)
    a = zarr.create_array({}, shape=(4, 20), chunks=(1, 2), dtype="i4")
    runs = zi.Intervals([0, 10], [4, 19])
    assert np.asarray(a.oindex[:0, runs]).shape == (0, 13)
    assert a.lazy.oindex[:0, runs].result().shape == (0, 13)


def test_interval_destination_only_expands_for_gaps() -> None:
    from zarr.core.indexing import OrthogonalIndexer

    data = np.arange(16)
    a = zarr.create_array({}, data=data, chunks=(8,))
    runs = zi.Intervals([0, 5, 9, 12, 0], [3, 7, 11, 14, 2])
    first, second = OrthogonalIndexer(runs, a.shape, a.async_array._chunk_grid, for_read=True)
    assert isinstance(first.out_selection, tuple)
    assert_array_equal(first.out_selection[0], [0, 1, 2, 3, 4, 9, 10])
    assert second.out_selection == (slice(5, 9),)
    assert_array_equal(a.oindex[runs], data[runs.indices()])
    assert_array_equal(a.lazy.oindex[runs].result(), data[runs.indices()])


def test_interval_maps_are_not_public_selectors() -> None:
    a = zarr.create_array({}, shape=(8,), chunks=(4,), dtype="i4")
    view = a.lazy.oindex[zi.Intervals([1, 4], [3, 6])]
    raw_map: Any = view.transform.output[0]
    with pytest.raises(IndexError, match="unsupported selection"):
        a.oindex[raw_map]


def test_narrow_interval_view_before_materializing(monkeypatch: pytest.MonkeyPatch) -> None:
    a = zarr.create_array({}, shape=(2**30,), chunks=(4096,), dtype="i4", fill_value=7)
    view = a.lazy.oindex[zi.Intervals([0], [a.shape[0]])]
    monkeypatch.setattr(zi.Intervals, "indices", None)
    assert_array_equal(view.oindex[[]].result(), np.empty(0, dtype="i4"))
    assert_array_equal(view.oindex[[1, 0, 1]].result(), [7, 7, 7])
