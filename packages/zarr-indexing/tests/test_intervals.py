from __future__ import annotations

import copy
import pickle
from dataclasses import replace
from typing import Any

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from zarr_indexing import (
    BoundsCheckError,
    ConstantMap,
    DimensionMap,
    IndexedSet,
    IndexTransform,
    Intervals,
    IntervalSet,
    LazyArray,
    iter_filled,
    plan_chunks,
)
from zarr_indexing.grid import dimension_grids_from_chunks
from zarr_indexing.intervals import IntervalArrayMap
from zarr_indexing.writer import write_into


def r_(lo: list[int], hi: list[int]) -> np.ndarray[Any, Any]:
    """The oracle: what `np.r_[lo[0]:hi[0], ...]` selects, built without `Intervals`."""
    pieces = [np.arange(a, b) for a, b in zip(lo, hi, strict=True)]
    return np.concatenate(pieces).astype(np.intp) if pieces else np.empty(0, dtype=np.intp)


@pytest.fixture
def no_full_list(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fail if anything lists every selected index."""

    def fail(self: object) -> np.ndarray[Any, Any]:
        raise AssertionError("built the full index array")

    monkeypatch.setattr(Intervals, "indices", fail)
    monkeypatch.setattr(IntervalArrayMap, "index_array", property(fail))


def test_apply_points_to_long_runs(no_full_list: None) -> None:
    end = int(np.iinfo(np.intp).max)
    t = IndexTransform.from_shape((end,)).oindex[Intervals([end - 2, 0], [end, end - 2])]
    assert t.apply((1,)) == (end - 1,)
    assert IndexTransform.from_shape((0,)).compose(t).domain.shape == (0,)
    assert IndexTransform.from_shape((1,)).compose(t).apply((0,)) == (end - 2,)
    shifted = t.translate_domain_by((-1,))
    points = np.array([[-1], [1], [end - 2], [1]], dtype=np.intp)
    np.testing.assert_array_equal(shifted.apply_many(points), [[end - 2], [0], [end - 3], [0]])


def test_indices_are_np_r() -> None:
    assert Intervals([5, 0, 3, 3], [8, 2, 3, 4]).indices().tolist() == [5, 6, 7, 0, 1, 3]
    assert Intervals([], []).indices().tolist() == []


def test_equality_hash_and_normalization() -> None:
    assert Intervals([1, 5], [3, 9]) == Intervals([1, 5], [3, 9]) != Intervals([1], [3])
    assert hash(Intervals([1, 3], [3, 4])) == hash(Intervals([1], [4]))  # touching merged
    assert repr(Intervals([3, 1], [3, 3])) == "Intervals(lo=[1], hi=[3])"  # empty ones dropped
    assert (
        repr(Intervals([0, 2, 5], [2, 4, 7])) == "Intervals(lo=[0, 5], hi=[4, 7])"
    )  # touching merged


@pytest.mark.parametrize(
    ("lo", "hi", "error"),
    [
        ([0, 1], [1], ValueError),
        ([[0]], [[1]], ValueError),
        ([3], [2], ValueError),
        ([0.5], [1], TypeError),
        (np.array([0], np.uint64), np.array([2**63 + 5], np.uint64), OverflowError),
        ([0, 0], [2**62, 2**62], OverflowError),
        ([0, 0, 0], [2**63 - 1] * 3, OverflowError),
    ],
    ids=["lengths", "2-d", "hi-below-lo", "float", "uint64-value", "size", "size-past-uint64"],
)
def test_validation(lo: Any, hi: Any, error: type[Exception]) -> None:
    with pytest.raises(error):
        Intervals(lo, hi)


@st.composite
def cases(
    draw: st.DrawFn,
) -> tuple[LazyArray, np.ndarray[Any, Any], tuple[Any, ...], np.ndarray[Any, Any]]:
    """A strided or reversed view with a nonzero origin, an oindex key holding `Intervals`,
    and the expected values."""
    rank = draw(st.integers(1, 3))
    axis = draw(st.integers(0, rank - 1))
    extents = [draw(st.integers(1, 3)) for _ in range(rank)]
    extents[axis] = draw(st.integers(1, 20))
    offset = draw(st.integers(1, 3))
    step = draw(st.sampled_from([1, 2, -1]))
    rows = [offset + 2 * extents[0], *extents[1:]]
    source = np.arange(int(np.prod(rows))).reshape(rows)
    first = offset + extents[0] - 1 if step < 0 else offset
    window = slice(first, first + step * extents[0], step)
    view_values = source[window]

    def intervals(extent: int) -> tuple[Intervals, np.ndarray[Any, Any]]:
        lo = draw(st.lists(st.integers(0, extent), max_size=6))
        hi = [draw(st.integers(a, extent)) for a in lo]
        return Intervals(lo, hi), r_(lo, hi)

    key: list[Any] = []
    takes: list[Any] = []
    for j in range(rank):
        kind = (
            "intervals"
            if j == axis
            else draw(st.sampled_from(["slice", "int", "list", "intervals"]))
        )
        if kind == "intervals":
            entry, take = intervals(extents[j])
        elif kind == "int":
            entry = take = draw(st.integers(0, extents[j] - 1))
        elif kind == "list":
            entry = take = draw(st.lists(st.integers(0, extents[j] - 1), min_size=1, max_size=4))
        else:
            entry, take = slice(None), np.arange(extents[j])
        key.append(entry)
        takes.append(take)
    expected = view_values
    for j in reversed(range(rank)):  # last axis first, so a dropped axis shifts none still to come
        expected = np.take(expected, takes[j], axis=j)
    parts = tuple(draw(st.integers(1, n)) for n in source.shape)
    view = LazyArray.from_numpy(source).with_parts(parts)[window]
    return view, view_values, tuple(key), expected


@settings(deadline=None)
@given(case=cases())
def test_matches_numpy(case: Any) -> None:
    view, _, key, expected = case
    selected = view.oindex[key]
    np.testing.assert_array_equal(selected.result(), expected)
    np.testing.assert_array_equal(selected.unpartitioned().result(), expected)


def test_same_map_as_the_index_list() -> None:
    t = IndexTransform.from_shape((40, 3))
    by_intervals = t.oindex[Intervals([1, 9], [4, 11]), :]
    by_list = t.oindex[np.r_[1:4, 9:11], :]
    assert by_intervals == by_list
    assert hash(by_intervals) == hash(by_list)
    assert by_intervals.to_json() == by_list.to_json()
    assert pickle.loads(pickle.dumps(by_intervals)) == by_list


@pytest.mark.usefixtures("no_full_list")
def test_pickle_and_copy_keep_intervals() -> None:
    n = 10**12
    transform = IndexTransform.from_shape((n,)).oindex[Intervals([0, n - 10**9], [10**9, n])]
    data = pickle.dumps(transform)
    assert len(data) < 2000
    restored = pickle.loads(data).output[0]
    assert isinstance(restored, IntervalArrayMap)
    assert "IntervalArrayMap(Intervals(" in repr(restored)
    assert "array(2000000000)" in transform.selection_repr
    for selector in (
        pickle.loads(pickle.dumps(restored.intervals)),
        copy.deepcopy(restored.intervals),
    ):
        with pytest.raises(ValueError, match="read-only"):
            selector.hi[0] = 1


def test_intervals_cannot_change_after_selecting() -> None:
    lo, hi = np.array([1, 9]), np.array([4, 12])
    selector = Intervals(lo, hi)
    transform = IndexTransform.from_shape((20,)).oindex[selector]
    lo[0], hi[1] = 0, 10
    for bounds in (selector.lo, selector.hi):
        bounds.resize((1, 2))
    assert selector.lo.shape == selector.hi.shape == (2,)
    np.testing.assert_array_equal(selector.indices(), [1, 2, 3, 9, 10, 11])
    with pytest.raises(ValueError, match="read-only"):
        selector.hi[1] = 10
    with pytest.raises(ValueError, match="WRITEABLE"):
        selector.hi.flags.writeable = True
    with pytest.raises(AttributeError, match="immutable"):
        selector.hi = np.array([4, 10])
    with pytest.raises(AttributeError, match="immutable"):
        del selector.lo
    m = transform.output[0]
    with pytest.raises(AttributeError, match="immutable"):
        m.intervals = selector  # type: ignore[misc]
    with pytest.raises(AttributeError, match="immutable"):
        del m.intervals  # type: ignore[misc]
    with pytest.raises(ValueError, match="WRITEABLE"):
        m.index_array.flags.writeable = True
    m.index_array.resize((2, 3))
    assert m.index_array.shape == (6,)
    assert transform == IndexTransform.from_shape((20,)).oindex[r_([1, 9], [4, 12])]


def test_empty_intervals_may_lie_outside_like_np_r() -> None:
    source = np.arange(12)
    view = LazyArray.from_numpy(source).oindex[Intervals([13, 0, 5], [13, 2, 7])]
    np.testing.assert_array_equal(view.result(), source[np.r_[13:13, 0:2, 5:7]])
    t = IndexTransform.from_shape((12,)).oindex[Intervals([13, 0, 5], [13, 2, 7])]
    assert t == IndexTransform.from_shape((12,)).oindex[[0, 1, 5, 6]]


def test_write_through_intervals() -> None:
    target = np.zeros((12, 2), dtype=int)
    values = np.arange(10).reshape(5, 2)
    LazyArray.from_numpy(target).with_parts((4, 2)).oindex[Intervals([9, 1], [11, 4]), :] = values
    expected = np.zeros((12, 2), dtype=int)
    expected[r_([9, 1], [11, 4])] = values
    np.testing.assert_array_equal(target, expected)


def test_one_index_is_a_constant_and_none_is_empty() -> None:
    t = IndexTransform.from_shape((10,))
    assert t.oindex[Intervals([4, 7], [5, 7])].output[0] == ConstantMap(4)
    assert LazyArray.from_numpy(np.arange(10)).oindex[Intervals([3], [3])].shape == (0,)


@pytest.mark.usefixtures("no_full_list")
def test_basic_selection_preserves_runs() -> None:
    source = np.arange(2 * 40 * 3).reshape(2, 40, 3)
    view = LazyArray.from_numpy(source)
    runs = Intervals([30, 2, 30], [34, 8, 34])
    selected = view.oindex[:, runs, :]
    assert selected[:].transform == view.oindex[:, runs, :].transform
    rows = source[:, r_([30, 2, 30], [34, 8, 34]), :]
    for key in (
        np.s_[1, :, 1],
        np.s_[None, :, 2:12, ::-1],
        np.s_[:, 4:10, :],
        np.s_[:, 4:5, :],
        np.s_[:, 4, :],
        np.s_[:, :0, :],
    ):
        np.testing.assert_array_equal(selected[key].result(), rows[key])
    np.testing.assert_array_equal(selected[:, 2:12][:, 3:9].result(), rows[:, 5:11])


def test_named_intervals_suggest_positional_selection() -> None:
    view = LazyArray.from_numpy(np.arange(10)).with_dim_names(["row"])
    with pytest.raises(IndexError, match=r"\.oindex"):
        view.select_by_name({"row": Intervals([2], [5])})


def test_further_selections_stay_correct() -> None:
    source = np.arange(40 * 3).reshape(40, 3)
    rows = source[r_([30, 2, 10], [34, 8, 15])]
    view = LazyArray.from_numpy(source).oindex[Intervals([30, 2, 10], [34, 8, 15]), :]
    np.testing.assert_array_equal(view[2:9, ::-1].result(), rows[2:9, ::-1])
    np.testing.assert_array_equal(view.vindex[[0, 14], [2, 1]].result(), rows[[0, 14], [2, 1]])


@pytest.mark.parametrize(
    ("select", "error", "match"),
    [
        (lambda v, t: v.oindex[Intervals([8], [11])], IndexError, "intervals out of bounds"),
        (lambda v, t: v.oindex[Intervals([-3], [-1])], IndexError, "intervals out of bounds"),
        (lambda v, t: v[Intervals([1], [3])], IndexError, "unsupported selection type"),
        (lambda v, t: v.vindex[Intervals([1], [3])], IndexError, "oindex"),
        (lambda v, t: t.oindex[Intervals([8], [11])], BoundsCheckError, "out of bounds"),
        (lambda v, t: t.vindex[Intervals([1], [3])], IndexError, "oindex"),
        (lambda v, t: t.select(Intervals([1], [3]), mode="vectorized"), IndexError, "oindex"),
    ],
    ids=[
        "view-bounds",
        "view-negative",
        "view-basic",
        "view-vindex",
        "transform-bounds",
        "transform-vindex",
        "select-vectorized",
    ],
)
def test_errors(select: Any, error: type[Exception], match: str) -> None:
    view = LazyArray.from_numpy(np.arange(10))
    with pytest.raises(error, match=match):
        select(view, IndexTransform.from_shape((10,)))


@pytest.mark.usefixtures("no_full_list")
def test_planning_reading_and_bounds_never_build_the_index_array() -> None:
    source = np.arange(40 * 3).reshape(40, 3)
    view = (
        LazyArray.from_numpy(source)
        .with_parts((8, 3))
        .oindex[Intervals([30, 2, 10], [34, 8, 15]), :]
    )
    assert isinstance(view.transform.output[0], IntervalArrayMap)
    np.testing.assert_array_equal(view.result(), source[r_([30, 2, 10], [34, 8, 15])])
    assert view.bounding_box() == ((2, 34), (0, 3))
    assert "array(15)" in repr(view)
    window = view.transform.compose(IndexTransform.from_shape((40, 3)).translate((5, 0)))
    assert isinstance(window.output[0], IntervalArrayMap)


@pytest.mark.usefixtures("no_full_list")
def test_writer_bounds_check_never_builds_the_index_array() -> None:
    transform = IndexTransform.from_shape((20,)).oindex[Intervals([2, 12], [5, 15])]
    with pytest.raises(IndexError, match="outside the source shape"):
        write_into(np.zeros(10), transform, 1)


def test_pieces_keep_request_order_within_a_chunk() -> None:
    # 300 one-index intervals alternating between two chunks.
    lo = np.arange(300) % 2 * 8 + np.arange(300) // 2 % 8
    transform = IndexTransform.from_shape((16,)).oindex[Intervals(lo, lo + 1)]
    (axis,) = (
        plan_chunks(transform, dimension_grids_from_chunks((8,), shape=(16,))).partition().sets
    )
    assert isinstance(axis, IntervalSet)
    for row in range(len(axis)):
        origins = axis.origin[axis.run(row)]
        assert (np.diff(origins) > 0).all()


@pytest.mark.parametrize(("offset", "coordinate"), [(15, 26), (-5, -4)], ids=["above", "below"])
def test_out_of_grid_error_names_the_coordinate(offset: int, coordinate: int) -> None:
    selected = IndexTransform.from_shape((20,)).oindex[Intervals([1, 9], [4, 12])]
    transform = selected.translate((offset,))
    with pytest.raises(IndexError, match=f"index {coordinate} is out of bounds"):
        list(plan_chunks(transform, dimension_grids_from_chunks((4,), shape=(25,))))


def test_plan_of_huge_intervals_is_per_interval() -> None:
    n = 10**12
    transform = IndexTransform.from_shape((n,)).oindex[Intervals([0, n - 10**9], [10**9, n])]
    (axis,) = (
        plan_chunks(transform, dimension_grids_from_chunks((10**6,), shape=(n,))).partition().sets
    )
    assert isinstance(axis, IntervalSet)
    assert axis.extent.size == 2000
    assert int(axis.extent.sum()) == 2 * 10**9


def test_planning_near_the_intp_limit_overflows_cleanly() -> None:
    transform = (
        IndexTransform.from_shape((20,)).oindex[Intervals([0], [20])].translate((2**63 - 10,))
    )
    with pytest.raises(OverflowError):
        list(plan_chunks(transform, dimension_grids_from_chunks((4,), shape=(2**63 - 1,))))


def test_pieces_merge_and_single_pieces_are_slices() -> None:
    # [0, 2) and [2, 4) continue each other: one piece filling the chunk.
    transform = IndexTransform.from_shape((8,)).oindex[Intervals([0, 2, 5], [2, 4, 7])]
    plan = plan_chunks(transform, dimension_grids_from_chunks((4,), shape=(8,)))
    axis = plan.partition().sets[0]
    assert isinstance(axis, IntervalSet)
    assert axis.extent.tolist() == [4, 2]
    first, second = list(plan)
    assert isinstance(first.chunk_transform.output[0], DimensionMap)
    assert first.coverage == "full"
    assert second.coverage == "partial"


@pytest.mark.parametrize(
    ("starts", "contiguous"),
    [([4, 0, 8, 12], True), ([4, 8, 0, 12], False)],
)
def test_fragmented_interval_placement(starts: list[int], contiguous: bool) -> None:
    data = np.arange(16)
    runs = Intervals(starts, np.add(starts, 2))
    view = LazyArray(data).with_parts((8,)).oindex[runs]
    out = np.empty(view.shape, dtype=data.dtype)
    for part in view.parts():
        assert isinstance(part.out_selection[0], slice) == contiguous
        out[part.out_selection] = part.view.result()
    np.testing.assert_array_equal(out, data[runs.indices()])


@pytest.mark.parametrize("width", [8, 1_000_000])
@pytest.mark.parametrize("interleaved", [False, True])
def test_interval_reuse_depends_on_selected_points(width: int, interleaved: bool) -> None:
    # Each row selects four points. A contiguous destination leaves space
    # for another source row, even when the underlying chunks are very wide.
    starts = np.array([0, 4, width, width + 4, 2 * width, 2 * width + 4])
    if interleaved:
        starts = starts.reshape(3, 2).T.ravel()
    shape = (2, 3 * width)
    grids = dimension_grids_from_chunks((1, width), shape=shape)
    t = IndexTransform.from_shape(shape).oindex[:, Intervals(starts, starts + 2)]
    partition = plan_chunks(t, grids).partition()
    projections = list(partition)
    assert [p.chunk_coords for p in projections] == list(np.ndindex((2, 3)))
    maps = [p.chunk_transform.output[1] for p in projections]
    assert maps[0] is maps[3]
    assert (maps[1] is maps[4]) == (not interleaved)
    assert maps[2] is not maps[5]
    assert next(iter(partition)).chunk_transform.output[1] is not maps[0]


@pytest.mark.parametrize("step", [-2, -1, 2])
@pytest.mark.usefixtures("no_full_list")
def test_single_run_on_strided_view_stays_affine(step: int) -> None:
    source = np.arange(40)
    view = LazyArray.from_numpy(source).with_parts((8,))[::step]
    selected = view.oindex[Intervals([3, 8], [8, 15])]
    np.testing.assert_array_equal(selected.result(), source[::step][3:15])


def test_strided_view_falls_back_to_the_index_list() -> None:
    source = np.arange(40)
    view = LazyArray.from_numpy(source).with_parts((8,))[::2].oindex[Intervals([3, 0], [6, 2])]
    (axis,) = (
        plan_chunks(view.transform, dimension_grids_from_chunks((8,), shape=(40,))).partition().sets
    )
    assert isinstance(axis, IndexedSet)
    np.testing.assert_array_equal(view.result(), source[::2][r_([3, 0], [6, 2])])


@pytest.mark.parametrize(
    "shift",
    [
        lambda t: t,
        lambda t: t.translate((5,)),
        lambda t: t.translate_domain_by((3,)),
        lambda t: t.translate_domain_by((-7,)),
    ],
    ids=["plain", "storage-offset", "domain-origin", "negative-domain-origin"],
)
@pytest.mark.parametrize("chunks", [(4,), ((3, 5, 2, 7, 8),)], ids=["regular", "irregular"])
def test_plan_maps_every_cell_like_the_index_list(shift: Any, chunks: Any) -> None:
    lo, hi = [9, 1, 4, 13], [12, 3, 8, 13]
    transform = shift(IndexTransform.from_shape((20,)).oindex[Intervals(lo, hi)])
    expected = shift(IndexTransform.from_shape((20,)).oindex[r_(lo, hi)])
    assert isinstance(transform.output[0], IntervalArrayMap)
    grids = dimension_grids_from_chunks(chunks, shape=(25,))
    mapped: dict[int, int] = {}
    planned = 0
    for p in plan_chunks(transform, grids):
        points = np.arange(p.chunk_transform.domain.shape[0]).reshape(-1, 1)
        cells = p.cell_transform.apply_many(points)[:, 0]
        storage = p.chunk_transform.apply_many(points)[:, 0] + p.chunk_domain.inclusive_min[0]
        mapped.update(zip(cells.tolist(), storage.tolist(), strict=True))
        planned += len(cells)
    lo_cell = expected.domain.inclusive_min[0]
    cells = np.arange(lo_cell, expected.domain.exclusive_max[0]).reshape(-1, 1)
    assert planned == len(mapped)  # no cell is planned twice
    assert mapped == dict(
        zip(cells[:, 0].tolist(), expected.apply_many(cells)[:, 0].tolist(), strict=True)
    )


def test_intervals_drop_indexed_axis_label() -> None:
    view = LazyArray.from_numpy(np.arange(12).reshape(4, 3)).with_dim_names(["row", "col"])
    runs = view.oindex[Intervals([2, 0, 2], [4, 1, 4]), :]
    expanded = view.oindex[[2, 3, 0, 2, 3], :]
    assert runs.transform.domain.labels == expanded.transform.domain.labels
    np.testing.assert_array_equal(runs.result(), expanded.result())


@pytest.mark.parametrize("chunk_size", [1, 2, 4])
def test_last_chunk_exclusive_bound_can_exceed_intp(chunk_size: int) -> None:
    end = int(np.iinfo(np.intp).max) + 1
    length = min(2, chunk_size)
    transform = IndexTransform.from_shape((length,)).oindex[Intervals([0], [length])]
    transform = transform.translate((end - chunk_size,))
    grids = dimension_grids_from_chunks((chunk_size,), shape=(end,))
    (projection,) = plan_chunks(transform, grids)
    assert projection.chunk_transform.domain.shape == (length,)
    assert projection.coverage == ("full" if chunk_size == length else "partial")


@pytest.mark.usefixtures("no_full_list")
def test_replaced_singleton_broadcasts_through_slices() -> None:
    t = IndexTransform.from_shape((10,)).oindex[Intervals([0], [5])]
    m = t.output[0]
    assert isinstance(m, IntervalArrayMap)
    updated = replace(t, output=(replace(m, intervals=Intervals([3], [4])),))
    assert updated.apply((2,)) == (3,)
    assert updated[1:4].domain.shape == (3,)
    assert updated[1:4].output == (ConstantMap(3),)


@pytest.mark.usefixtures("no_full_list")
def test_replace_affine_preserves_intervals() -> None:
    m = IndexTransform.from_shape((10, 2)).oindex[Intervals([5, 1], [9, 3]), :].output[0]
    assert isinstance(m, IntervalArrayMap)
    updated = replace(m, offset=4, stride=2)
    assert updated.intervals is m.intervals
    assert updated.shape == (6, 1)
    assert (updated.offset, updated.stride) == (4, 2)


@pytest.mark.usefixtures("no_full_list")
def test_iter_filled_with_repeated_runs() -> None:
    data = np.arange(120).reshape(12, 10)
    runs = Intervals([6, 1, 6], [9, 4, 9])
    view = LazyArray.from_numpy(data).with_parts((4, 5)).oindex[runs, runs]
    out = np.empty(view.shape, dtype=int)
    list(iter_filled([(view, out)]))
    idx = np.r_[6:9, 1:4, 6:9]
    np.testing.assert_array_equal(out, data[np.ix_(idx, idx)])


@pytest.mark.parametrize("mode", ["literal", "positional", "mixed"])
def test_iter_filled_with_integer_axis(mode: str) -> None:
    data = np.arange(3 * 20 * 2).reshape(3, 20, 2)
    runs = Intervals([11, 1, 11], [15, 5, 15])
    view = LazyArray.from_numpy(data).with_parts((2, 20, 2))
    if mode == "literal":
        transform = IndexTransform.from_shape(data.shape).oindex[2, runs, 1]
        selected = view[transform]
    elif mode == "mixed":
        selected = view.oindex[2, runs, Intervals([1], [2])]
        assert selected.shape == (12, 1)
    else:
        selected = view.oindex[2, runs, 1]
    expected = data[2, np.r_[11:15, 1:5, 11:15], 1].reshape(selected.shape)
    out = np.empty_like(expected)
    list(iter_filled([(selected, out)]))
    np.testing.assert_array_equal(out, expected)


def test_fragmented_intervals_with_strided_destination() -> None:
    data = np.arange(8192)
    starts = np.arange(0, data.size, 4)[::-1]
    view = LazyArray(data).with_parts((4096,)).oindex[Intervals(starts, starts + 2)]

    buf = np.full(2 * view.size, -1)
    list(iter_filled([(view, buf[::2])]))
    np.testing.assert_array_equal(buf[::2], (starts[:, None] + np.arange(2)).ravel())
    np.testing.assert_array_equal(buf[1::2], -1)


def test_interval_exclusive_end_above_intp(no_full_list: None) -> None:
    data = np.arange(12).reshape(2, 3, 2)
    shift = (0, 7, int(np.iinfo(np.intp).max) - 1)
    view = LazyArray.from_numpy(data)[
        IndexTransform.from_shape(data.shape).translate_domain_by(shift)
    ]
    selected = view.oindex[1, ..., Intervals([0], [2])]
    assert selected.transform.domain.inclusive_min == (7, 0)
    np.testing.assert_array_equal(selected.result(), data[1])


@pytest.mark.parametrize("axis", [0, 1])
def test_iter_filled_fragmented_rows(axis: int, no_full_list: None) -> None:
    data = np.arange(512 * 64).reshape(512, 64)
    rows = np.arange(0, 512, 2)[::-1]
    runs = Intervals(rows, rows + 1)
    if axis:
        data = data.T
        view = LazyArray(data).with_parts((1, 512)).oindex[:, runs]
    else:
        view = LazyArray(data).with_parts((512, 1)).oindex[runs, :]
    out = np.empty(view.shape, dtype=data.dtype)
    list(iter_filled([(view, out)]))
    np.testing.assert_array_equal(out, np.take(data, rows, axis=axis))


@pytest.mark.skipif(np.iinfo(np.intp).bits < 64, reason="requires 64-bit coordinates")
def test_oversized_trailing_edge_preserves_exact_interval_bounds() -> None:
    from zarr_indexing import VaryingDimension

    start = 2**53
    grid = VaryingDimension([start - 2, 3, 5, 2**63 - start - 6], extent=start + 6)
    t = IndexTransform.from_shape((start + 6,)).oindex[Intervals([start], [start + 3])]
    (axis,) = plan_chunks(t, [grid]).partition().sets
    assert isinstance(axis, IntervalSet)
    np.testing.assert_array_equal(axis.chunk, [1, 2])
    np.testing.assert_array_equal(axis.local_start, [2, 0])
    np.testing.assert_array_equal(axis.extent, [1, 2])


def test_interval_in_chunk_extending_beyond_intp() -> None:
    end = int(np.iinfo(np.intp).max) + 1
    grids = dimension_grids_from_chunks((3,), shape=(end + 1,))
    view = IndexTransform.from_shape((4,)).oindex[Intervals([2, 0], [4, 1])]
    plan = plan_chunks(view.translate((end - 4,)), grids)
    (axis,) = plan.partition().sets
    assert isinstance(axis, IntervalSet)
    assert int(axis.extent.sum()) == 3
    for row in range(len(axis)):
        group = axis.run(row)
        start = int(axis.chunk_start[row]) - (end - 4)
        np.testing.assert_array_equal(
            start + axis.local_start[group], np.array([2, 3, 0])[axis.origin[group]]
        )


@pytest.mark.parametrize("step", [2, -3])
def test_mixed_stride_interval_rows(step: int) -> None:
    data = np.arange(16 * 12).reshape(16, 12)
    runs = Intervals([0, 4, 6, 10], [2, 6, 8, 12])
    view = LazyArray.from_numpy(data).with_parts((5, 6)).oindex[::step, runs]
    out = np.empty(view.shape, dtype=data.dtype)
    list(iter_filled([(view, out)]))
    np.testing.assert_array_equal(out, data[::step, runs.indices()])


def test_mixed_point_axes_broadcast(no_full_list: None) -> None:
    data = np.arange(6 * 15 * 9).reshape(6, 15, 9)
    rows = np.array([4, 2, 4])
    cols = np.array([0, 3, 7, 0])
    runs = Intervals([8, 1, 8], [14, 5, 11])
    view = LazyArray(data).with_parts((3, 5, 4)).oindex[rows, runs, cols]
    out = np.empty(view.shape, dtype=data.dtype)
    list(iter_filled([(view, out)]))
    np.testing.assert_array_equal(out, data[np.ix_(rows, np.r_[8:14, 1:5, 8:11], cols)])


def test_selection_repr_preserves_large_offsets() -> None:
    start = 2**65
    t = IndexTransform.from_shape((4,)).oindex[Intervals([2, 0], [4, 1])]
    assert str(start + 2) in t.translate((start,)).selection_repr


def test_intervals_with_broadcast_axis() -> None:
    from zarr_indexing import IndexDomain, iter_values

    data = np.arange(20).reshape(4, 5)
    transform = IndexTransform(
        IndexDomain.from_shape((3, 5)), (DimensionMap(0, 0, 0), DimensionMap(1))
    ).oindex[:, Intervals([0, 3], [2, 5])]
    view = LazyArray.from_numpy(data).with_parts(data.shape)[transform]
    (actual,) = iter_values([view])
    np.testing.assert_array_equal(actual, np.tile([0, 1, 3, 4], (3, 1)))


@pytest.mark.parametrize("offset", [0, 3, -2])
def test_normalize_intervals_matches_transform(offset: int, no_full_list: None) -> None:
    from zarr_indexing.boundary import normalize_intervals

    runs = Intervals([7, 2, 7], [11, 6, 9])
    grids = dimension_grids_from_chunks((4,), shape=(16,))
    selected = normalize_intervals(IntervalArrayMap(runs, 0, 1, offset, 1), 16)
    assert isinstance(selected, IndexTransform)
    (axis,) = plan_chunks(selected, grids).partition().sets
    assert isinstance(axis, IntervalSet)
    transform = IndexTransform.from_shape((16,)).translate_domain_by((-offset,))
    (expected,) = plan_chunks(transform.oindex[runs], grids).partition().sets
    assert isinstance(expected, IntervalSet)
    for column in (
        "chunk",
        "chunk_start",
        "chunk_extent",
        "pointer",
        "local_start",
        "extent",
        "origin",
    ):
        np.testing.assert_array_equal(getattr(axis, column), getattr(expected, column))


@pytest.mark.parametrize("offset", [int(np.iinfo(np.intp).max) - 3, np.int8(124)])
def test_normalize_interval_slice_bounds(offset: int, no_full_list: None) -> None:
    from zarr_indexing.boundary import normalize_intervals

    end = int(offset) + 4
    runs = IntervalArrayMap(Intervals([0], [4]), 0, 1, offset, 1)
    assert normalize_intervals(runs, end) == slice(end - 4, end)
    with pytest.raises(IndexError, match="outside array bounds"):
        normalize_intervals(runs, end - 1)
    with pytest.raises(ValueError, match="unit stride"):
        normalize_intervals(replace(runs, stride=2), end)
