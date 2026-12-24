"""Iterate over many declared selections, reading shared chunks once.

A `LazyArray` view is a selection that has been declared but not read, so "many
selections" is any iterable of views. An item can also be a mapping of names to views,
for arrays that are read together:

- `iter_values` yields the values of each selection, in the order given.
- `iter_by_chunk` yields the selections in an order that keeps chunks in use together.
- `iter_filled` fills a destination declared for each selection, one chunk at a time, and
  yields each destination once it is complete.
- `read_stacked` reads a batch of selections into new arrays.

Views share chunks when they derive from one `LazyArray`, so wrap a source once, and
choose its reader and parts before deriving views. `select_together` takes the same
region of several arrays by dimension name.

Batching, shuffling, filtering and pairing are ordinary Python around them:

```python
tiles = [image[y : y + 64, x : x + 64] for y in range(0, 961, 32) for x in range(0, 961, 32)]
batch = read_stacked(tiles)
for tile in iter_values(tiles): ...
for i, tile in iter_by_chunk(tiles): ...  # nothing is read
for sample in iter_values({"x": series[t], "y": series[t + 2]} for t in range(100)): ...
for i, tile in iter_filled(zip(tiles, np.empty((len(tiles), 64, 64)))): ...  # one array
for i, tile in iter_filled(zip(tiles, [np.empty(t.shape) for t in tiles])): ...  # separate
```

Each iterator plans all the selections it is given before it reads, and shares chunks among
all of them. For more selections than that suits, or an endless sampler, iterate over
windows. A larger window loads fewer chunks twice:

```python
for window in itertools.batched(sampler(), 1024):
    batch = read_stacked(window)
```

Planning can cost more than copying, and every function plans what it is given.
`plan_selection` does it once for a selection that is used again, such as a training sample
in every epoch. The iterators and `read_stacked` take its result in place of the selection:

```python
samples = [plan_selection(tile) for tile in tiles]
len(set().union(*(sample.chunks for sample in samples)))  # how many chunks they need
for epoch in range(10):
    batch = read_stacked(random.sample(samples, 64))
```

Iterating a one-dimensional array yields scalars, which cannot be written to. Use
`[out[i, ...] for i in range(len(out))]` for destinations of scalar selections.
"""

# This module works on the internals of `LazyArray` and of its own `SelectionPlan`.
# pyright: reportPrivateUsage=false

from __future__ import annotations

from collections import deque
from collections.abc import Mapping
from dataclasses import dataclass, field
from itertools import product
from math import prod
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from zarr_indexing.chunk_resolution import (
    GridPartition,
    IndexedSet,
    IntervalSet,
    StridedSet,
    _data_size,
    plan_chunks,
)
from zarr_indexing.domain import IndexDomain
from zarr_indexing.intervals import concat_ranges
from zarr_indexing.lazy_array import LazyArray, _partition_out_selection
from zarr_indexing.reader import (
    _decompose_basic,
    _decompose_unit_step,
    _lower,
)
from zarr_indexing.transform import IndexTransform

if TYPE_CHECKING:
    from collections.abc import Generator, Hashable, Iterable, Iterator, Sequence
    from concurrent.futures import Executor, Future

    import numpy.typing as npt


__all__ = [
    "ChunkRead",
    "Selection",
    "SelectionPlan",
    "iter_by_chunk",
    "iter_chunk_reads",
    "iter_filled",
    "iter_values",
    "plan_selection",
    "read_stacked",
    "select_together",
]

# The module has three layers. `plan_selection` finds the pieces of a selection without
# reading. `_load` is the only code that reads, and yields chunks in the order they are first
# needed. `_place` copies one piece out of a loaded chunk. An asynchronous version needs a
# loader of its own, and loops that await it and the writes to `LazyArray` destinations.

type Selection = LazyArray | Mapping[str, LazyArray] | SelectionPlan
"""A declared selection: one view, a mapping of names to views, or a plan of either."""


@dataclass(frozen=True, slots=True)
class _IntervalRow:
    """Resolve one chunk's intervals only when copying into the result."""

    axis: IntervalSet
    row: int
    start: int
    allow_indices: bool

    def __iter__(
        self,
    ) -> Iterator[tuple[slice, slice] | tuple[npt.NDArray[np.intp], npt.NDArray[np.intp]]]:
        span = self.axis.run(self.row)
        starts = self.axis.local_start[span]
        lengths = self.axis.extent[span]
        origins = self.axis.origin[span]
        # Bound total index storage. One longer fragment should not force
        # thousands of short fragments through individual slice assignments.
        if self.allow_indices and lengths.size >= 256 and lengths.sum() <= 32 * lengths.size:
            local = starts - self.start
            yield concat_ranges(local, local + lengths), concat_ranges(origins, origins + lengths)
            return
        for start, n, pos in zip(starts.tolist(), lengths.tolist(), origins.tolist(), strict=True):
            offset = start - self.start
            yield slice(offset, offset + n), slice(pos, pos + n)


type _AxisRuns = _IntervalRow | tuple[tuple[slice, slice], ...]
type _AxisGroup = tuple[int, slice, _AxisRuns]


@dataclass(frozen=True, slots=True)
class ChunkRead:
    """One touched chunk of a selection and its zero-origin result placement.

    Apply `crop` to the chunk at `chunk_coords`, then call `place` with
    the cropped block and the destination for the whole selection.
    Use `chunk[(*read.crop, ...)]` to preserve a zero-dimensional array
    even when its element is a Python object.
    """

    chunk_coords: tuple[int, ...]
    crop: tuple[slice, ...]
    _placement: IndexTransform | tuple[_AxisRuns, ...]
    _selection: tuple[Any, ...] = ()
    _drop_axes: tuple[int, ...] = ()

    def place(self, block: Any, out: Any) -> None:
        """Assign an already cropped block to the destination for the whole selection."""
        runs = self._placement
        if isinstance(runs, IndexTransform):
            out[(*self._selection, ...)] = _lower(block, runs)
            return
        if self._drop_axes:
            block = block.squeeze(axis=self._drop_axes)
        if len(runs) == 1:
            for src, dst in runs[0]:
                out[dst] = block[src]
        else:
            for parts in product(*runs):
                srcs, dsts = zip(*parts, strict=True)
                out[dsts] = block[srcs]


def iter_chunk_reads(partition: GridPartition) -> Iterator[ChunkRead]:
    """Project a storage partition into chunk-local crops and result placements.

    Yield once per touched chunk. Unit-stride slices and intervals in axis
    order normally use slices. Highly fragmented short runs and general
    selections use a residual transform over the crop. No source is read.

    Examples
    --------
    >>> from zarr_indexing import IndexTransform, Intervals, dimension_grids_from_chunks
    >>> transform = IndexTransform.from_shape((8,)).oindex[Intervals([5, 1], [7, 3])]
    >>> grids = dimension_grids_from_chunks((8,), (8,))
    >>> partition = plan_chunks(transform, grids).partition()
    >>> out = np.empty(4, dtype=int)
    >>> for read in iter_chunk_reads(partition):
    ...     read.place(np.arange(8)[read.crop], out)
    >>> out.tolist()
    [5, 6, 1, 2]
    """
    yield from _iter_chunk_reads(partition, unit_step=True)


def _box_drops(partition: GridPartition) -> tuple[int, ...] | None:
    """Storage axes to squeeze for slice placement, or None for general projection."""
    shape = partition.transform.domain.shape
    if not shape or partition.joint_sets:
        return None

    # A fixed storage axis may supply a retained singleton dimension
    # or disappear under integer indexing. Match from left to right.
    dims = tuple(axis.input_dimension for axis in partition.sets)
    drop: list[int] = []
    runs: list[IntervalSet] = []
    for i, axis in enumerate(partition.sets):
        j = i - len(drop)
        if isinstance(axis, IntervalSet):
            runs.append(axis)
        elif not isinstance(axis, StridedSet):
            return None
        elif axis.input_dimension is None:
            if j in dims or j == len(shape) or shape[j] != 1:
                drop.append(i)
                continue
        elif axis.stride == 0:
            # A broadcast dimension repeats one value across the output.
            return None
        elif axis.stride != 1 and not any(isinstance(a, IntervalSet) for a in partition.sets):
            return None
        if axis.input_dimension is not None and axis.input_dimension != j:
            return None
    if len(dims) - len(drop) != len(shape):
        return None

    # One interval axis can use temporary indices alongside basic slices.
    # For fragmented outer products, keep the general projection path.
    if len(runs) > 1:
        rectangles = prod(a.extent.size for a in runs)
        # Compare average copy size so one long run cannot force a loop over
        # thousands of tiny rectangles. The products use Python integers.
        if (
            rectangles >= 256 * prod(a.chunk.size for a in runs)
            and prod(int(a.extent.sum()) for a in runs) <= 32 * rectangles
        ):
            return None
    return tuple(drop)


def _iter_chunk_reads(partition: GridPartition, *, unit_step: bool) -> Iterator[ChunkRead]:
    drop = _box_drops(partition)
    if drop is not None:
        yield from _boxes(partition, drop)
        return

    # A loader with the entire chunk in memory can slice it with strides.
    decompose = _decompose_unit_step if unit_step else _decompose_basic
    shift = tuple(-x for x in partition.transform.domain.inclusive_min)
    for projection in partition:
        crop, residual = decompose(projection.chunk_transform)
        selection = _partition_out_selection(projection.cell_transform.translate(shift))
        yield ChunkRead(projection.chunk_coords, crop, residual, selection)


def _axis_groups(
    axis: StridedSet | IndexedSet | IntervalSet, allow_indices: bool
) -> Iterator[_AxisGroup]:
    if isinstance(axis, IndexedSet):
        raise TypeError("indexed axes require general projections")
    if isinstance(axis, IntervalSet):
        rows = axis.pointer[:-1]
        starts = np.minimum.reduceat(axis.local_start, rows)
        stops = np.maximum.reduceat(axis.local_start + axis.extent, rows)
        for row, coord in enumerate(axis.chunk):
            lo = int(starts[row])
            yield int(coord), slice(lo, int(stops[row])), _IntervalRow(axis, row, lo, allow_indices)
    else:
        for row, coord in enumerate(axis.chunk):
            lo = int(axis.local_start[row])
            size = int(axis.extent[row])
            pos = int(axis.origin[row])
            if axis.stride in (0, 1):
                yield int(coord), slice(lo, lo + size), ((slice(0, size), slice(pos, pos + size)),)
                continue
            # A strided companion axis can still use slice copies for each run.
            step = axis.stride
            last = lo + (size - 1) * step
            crop = slice(min(lo, last), max(lo, last) + 1)
            yield int(coord), crop, ((slice(None, None, step), slice(pos, pos + size)),)


def _axis_product(
    axes: Sequence[StridedSet | IndexedSet | IntervalSet | tuple[_AxisGroup, ...]],
    allow_indices: bool,
) -> Iterator[tuple[_AxisGroup, ...]]:
    """Stream long axes without caching their entire Cartesian product inputs."""
    axis = axes[0]
    for group in axis if isinstance(axis, tuple) else _axis_groups(axis, allow_indices):
        if len(axes) == 1:
            yield (group,)
        else:
            for rest in _axis_product(axes[1:], allow_indices):
                yield (group, *rest)


def _boxes(partition: GridPartition, drop: tuple[int, ...]) -> Iterator[ChunkRead]:
    axes = partition.sets
    # A single axis can stream directly.
    if len(axes) == 1:
        for coord, crop, runs in _axis_groups(axes[0], True):
            yield ChunkRead((coord,), (crop,), (runs,))
        return

    # Multiple index arrays would pair coordinates instead of taking their product.
    allow_indices = sum(isinstance(axis, IntervalSet) for axis in axes) == 1

    # Reuse the same rows for small axes rather than rebuilding the inner
    # axis (including interval reductions) for every outer coordinate.
    rows = (
        product(*(_axis_groups(axis, allow_indices) for axis in axes))
        if max(partition.row_shape, default=0) <= 128
        else _axis_product(
            [tuple(_axis_groups(a, allow_indices)) if len(a) <= 128 else a for a in axes],
            allow_indices,
        )
    )
    for combination in rows:
        coords, crop, runs = zip(*combination, strict=True)
        if drop:
            runs = tuple(r for d, r in enumerate(runs) if d not in drop)
        yield ChunkRead(coords, crop, runs, _drop_axes=drop)


def select_together(
    views: Mapping[str, LazyArray], region: Mapping[str, int | slice | npt.ArrayLike]
) -> dict[str, LazyArray]:
    """Select a region from every view with `LazyArray.select_by_name`, where it applies.

    Each view is selected along the dimensions of `region` it has, and comes back whole if it
    has none of them. A view with dimensions but no names at all raises `ValueError`. The views
    must share a coordinate system: an array at another resolution needs a region of its own.

    Examples
    --------
    >>> import numpy as np
    >>> image = LazyArray(np.zeros((3, 8, 8))).with_dim_names(["c", "y", "x"])
    >>> row = LazyArray(np.arange(8)).with_dim_names(["y"])
    >>> sample = select_together({"image": image, "row": row}, {"c": 0, "y": slice(2, 5)})
    >>> sample["image"].shape, sample["row"].result().tolist()
    ((3, 8), [2, 3, 4])
    """
    selected: dict[str, LazyArray] = {}
    used: set[str] = set()
    for name, view in views.items():
        if view.dim_names is None and view.ndim > 0:
            raise ValueError(f"view {name!r} has no dimension names; use `with_dim_names`")
        own = () if view.dim_names is None else view.dim_names
        applies = {dim: wanted for dim, wanted in region.items() if dim in own}
        used.update(applies)
        selected[name] = view.select_by_name(applies)
    if len(used) < len(region):
        raise ValueError(f"no view has the dimensions {sorted(region.keys() - used)}")
    return selected


@dataclass(frozen=True, slots=True, eq=False, repr=False)
class SelectionPlan:
    """The chunks a selection needs and what it takes from each, made by `plan_selection`.

    It is what `plan_chunks` finds for each view, tied to the view's source, and serves reading
    only. It holds no values and sets no order: the function that takes it decides when to
    load each chunk. Rebuild cached plans after upgrading zarr-indexing.
    Their internal layout is version specific.
    """

    _single: bool
    """Whether the selection is one view, whose name is then empty, and not a mapping."""

    _views: dict[str, tuple[LazyArray, list[_Piece]]]
    """Each view and its pieces, by name."""

    @property
    def chunks(self) -> set[Hashable]:
        """A key for every chunk the selection needs, equal for a chunk that others need too.

        Views share chunks when they derive from one `LazyArray`, without a reader or parts of
        their own. Keys keep their sources alive. A source without a grid has a key for each view.
        """
        return {piece.key for _, pieces in self._views.values() for piece in pieces}


def plan_selection(selection: Selection) -> SelectionPlan:
    """Plan a selection once, to use it many times. Reads nothing.

    A plan takes memory for each chunk of its selection: 1 to 2 KB for a box, and more with
    index arrays, which grows with their length. That can exceed the values of a small
    selection. For more selections than that suits, pass them unplanned, window by window.
    A mapping is copied, and a selection that is already planned comes back as it is.

    Examples
    --------
    >>> import numpy as np
    >>> view = LazyArray(np.arange(6)).with_parts((2,))
    >>> first, second = plan_selection(view[1:4]), plan_selection(view[3:5])
    >>> len(first.chunks), len(first.chunks | second.chunks)
    (2, 3)
    >>> list(iter_values([first, second]))
    [array([1, 2, 3]), array([3, 4])]
    """
    if isinstance(selection, SelectionPlan):
        return selection
    single = isinstance(selection, LazyArray)
    views = {"": selection} if single else selection
    return SelectionPlan(single, {name: (view, _pieces(view)) for name, view in views.items()})


def iter_by_chunk[S: Selection](selections: Iterable[S]) -> Iterator[tuple[int, S]]:
    """Yield `(position, selection)` so that neighbors share chunks, without reading.

    Selections are sorted by where each of their views starts in the chunk grid, source by
    source. The axis along which the views together cover the most chunks, relative to how
    many one view spans, varies slowest. This is a heuristic: finding the order that keeps
    the fewest chunks in use is a hard problem. Mappings come out as new dictionaries.
    """
    # A mapping is copied as it comes, so that its producer may reuse it and its views live on.
    items = [cast("S", dict(s)) if isinstance(s, Mapping) else s for s in selections]
    sources: dict[Any, _Extent] = {}
    corners = [[_corner(*used, sources) for used in _chunk_coords(item)] for item in items]
    for extent in sources.values():
        extent.rank_axes()
    keys = [sorted(extent.sort_key(low) for extent, low in corner) for corner in corners]
    for i in sorted(range(len(items)), key=keys.__getitem__):
        yield i, items[i]


@dataclass(slots=True, eq=False)
class _Extent:
    """The chunks that the views of one source cover along each axis."""

    number: int
    axes: Any
    """The axes, from the one that varies slowest."""

    lows: list[Any] = field(default_factory=list[Any])
    highs: list[Any] = field(default_factory=list[Any])

    def rank_axes(self) -> None:
        if len(self.lows) > 0:
            lows, highs = np.stack(self.lows), np.stack(self.highs)
            covered = highs.max(axis=0) - lows.min(axis=0) + 1
            self.axes = np.argsort(-covered / (highs - lows + 1).mean(axis=0), kind="stable")

    def sort_key(self, low: Any) -> tuple[int, ...]:
        return (self.number, *low[self.axes].tolist())


def _chunk_coords(selection: Selection) -> list[tuple[LazyArray, Any]]:
    """Each view of a selection and the indices of its chunks, one row for each."""
    if isinstance(selection, SelectionPlan):
        return [
            (
                view,
                []
                if view._parts is None
                else np.array([p.read.chunk_coords for p in pieces], np.intp),
            )
            for view, pieces in selection._views.values()
        ]
    views = [selection] if isinstance(selection, LazyArray) else selection.values()
    used: list[tuple[LazyArray, Any]] = []
    for view in views:
        grids = view._parts
        coords: Any = (
            [] if grids is None else plan_chunks(view.transform, grids).partition().chunk_coords()
        )
        used.append((view, coords))
    return used


def _corner(view: LazyArray, coords: Any, sources: dict[Any, _Extent]) -> tuple[_Extent, Any]:
    """The lowest chunk index of a view on each axis, noting what its source's views cover."""
    grids = view._parts
    ndim = 0 if grids is None else len(grids)
    extent = sources.setdefault(_Source.of(view), _Extent(len(sources), np.arange(ndim)))
    if len(coords) == 0:
        return extent, np.zeros(ndim, np.intp)
    extent.lows.append(coords.min(axis=0))
    extent.highs.append(coords.max(axis=0))
    return extent, extent.lows[-1]


@dataclass(frozen=True, slots=True, eq=False)
class _Source:
    """What views must have in common to share chunks, by identity.

    Comparing grids by value would cost as much as they have chunks, for every view.
    """

    array: Any
    reader: Any
    plan_executor: Any
    grids: Any

    def __eq__(self, other: object) -> bool:
        return (
            isinstance(other, _Source)
            and self.array is other.array
            and self.reader is other.reader
            and self.plan_executor is other.plan_executor
            and self.grids is other.grids
        )

    def __hash__(self) -> int:
        return hash((id(self.array), id(self.reader), id(self.plan_executor), id(self.grids)))

    @classmethod
    def of(cls, view: LazyArray) -> _Source:
        return cls(view.array, view.reader, view.plan_executor, view._parts)


@dataclass(frozen=True, slots=True, eq=False)
class _Piece:
    """The part of a view that comes from one chunk."""

    source: _Source | LazyArray
    """Where the chunk is, or the view itself if its source has no grid."""

    chunk_domain: IndexDomain
    read: ChunkRead

    @property
    def key(self) -> Hashable:
        """Equal for pieces that come from the same chunk."""
        return self.source, self.read.chunk_coords

    def chunk(self) -> LazyArray:
        """The chunk as a view, to be read by a loader."""
        if isinstance(self.source, LazyArray):
            return self.source
        return LazyArray._derive(
            self.source.array,
            IndexTransform.identity(self.chunk_domain),
            self.source.grids,
            self.source.reader,
            self.source.plan_executor,
        )


def _pieces(view: LazyArray) -> list[_Piece]:
    """Plan a view: the chunks it needs and what it takes from each, without reading."""
    grids = view._parts
    if grids is None:
        # Without a grid there is nothing smaller than the source to share.
        whole = IndexTransform.from_shape(view.shape)
        return [_Piece(view, whole.domain, ChunkRead((), (), whole))]
    source = _Source.of(view)
    partition = plan_chunks(view.transform, grids).partition()
    pieces: list[_Piece] = []
    for read in _iter_chunk_reads(partition, unit_step=False):
        coords = read.chunk_coords
        low = tuple(g.chunk_offset(i) for g, i in zip(grids, coords, strict=True))
        high = tuple(x + _data_size(g, i) for x, g, i in zip(low, grids, coords, strict=True))
        pieces.append(_Piece(source, IndexDomain(low, high), read))
    return pieces


def _place(piece: _Piece, block: Any, out: Any) -> None:
    """Copy a piece from its loaded chunk to the array that collects the view's values."""
    piece.read.place(block[(*piece.read.crop, ...)], out)


def _load(
    pieces: Iterable[_Piece], prefetch: int, executor: Executor | None
) -> Generator[Any, None, None]:
    """Yield the chunk of each piece, the next `prefetch` of them read early by an executor."""
    if executor is None:
        for piece in pieces:
            yield piece.chunk().result()
        return
    running: deque[Future[Any]] = deque()
    try:
        for piece in pieces:
            running.append(executor.submit(piece.chunk().result))
            if len(running) > prefetch:
                yield running.popleft().result()
        while len(running) > 0:
            yield running.popleft().result()
    finally:
        for future in running:
            future.cancel()


@dataclass(slots=True, eq=False)
class _Chunk:
    """A chunk with pieces still to copy. Its block is `None` until it is loaded."""

    uses: int = 0
    block: Any = None


def iter_values(
    selections: Iterable[Selection], *, prefetch: int = 0, executor: Executor | None = None
) -> Generator[Any, None, None]:
    """Yield the values of each selection, in the order given.

    All selections are planned first, which costs no reads but keeps a plan of each in
    memory. Every chunk is then loaded once, kept while a later selection needs it, and
    dropped as soon as its last piece is copied. An order that scatters the uses of a chunk
    can hold most chunks at once; the order of `iter_by_chunk` usually holds fewer. Sources
    without a grid have no chunks, and each view of one is read by itself.

    An `executor` reads chunks elsewhere, and the next `prefetch` chunks early. Closing the
    iterator cancels what has not started.
    """
    chunks: dict[Any, _Chunk] = {}
    first_uses: list[_Piece] = []
    planned: deque[SelectionPlan] = deque()
    for selection in selections:
        planned.append(plan_selection(selection))
        for _, pieces in planned[-1]._views.values():
            for piece in pieces:
                if piece.key not in chunks:
                    chunks[piece.key] = _Chunk()
                    first_uses.append(piece)
                chunks[piece.key].uses += 1
    blocks = _load(first_uses, prefetch, executor)
    try:
        while len(planned) > 0:
            yield _assemble(planned.popleft(), chunks, blocks)
    finally:
        blocks.close()


def _assemble(planned: SelectionPlan, chunks: dict[Any, _Chunk], blocks: Iterator[Any]) -> Any:
    values: dict[str, Any] = {}
    for name, (view, pieces) in planned._views.items():
        values[name] = view._output_buffer(view.shape)
        for piece in pieces:
            chunk = chunks[piece.key]
            if chunk.block is None:
                # Blocks come in the order in which first pieces come up here.
                chunk.block = next(blocks)
            _place(piece, chunk.block, values[name])
            chunk.uses -= 1
            if chunk.uses == 0:
                del chunks[piece.key]
    return values[""] if planned._single else values


@dataclass(slots=True, eq=False)
class _Target:
    """A view and where its values go."""

    view: LazyArray
    destination: Any
    missing: int
    """How many pieces are still to come."""

    buffer: Any = None
    """Collects the values for a `LazyArray` destination, which is written all at once."""

    def place(self, piece: _Piece, block: Any) -> None:
        lazy = isinstance(self.destination, LazyArray)
        if lazy and self.buffer is None:
            self.buffer = self.view._output_buffer(self.view.shape)
        _place(piece, block, self.buffer if lazy else self.destination)
        self.missing -= 1
        if lazy and self.missing == 0:
            self.destination.write(self.buffer)
            self.buffer = None


def iter_filled(
    pairs: Iterable[tuple[Selection, Any]], *, prefetch: int = 0, executor: Executor | None = None
) -> Generator[tuple[int, Any], None, None]:
    """Fill a destination for each selection, and yield `(position, destination)` when complete.

    The destination of a view is a NumPy array of its shape, which can be a region of a
    larger one, or a writable `LazyArray` view. The destination of a mapping of views is a
    mapping with the same names, one of its own for each selection. Only iterating reads and
    writes, so run it to the end to fill them all.

    Destinations complete in no particular order. That lets every chunk be loaded once,
    copied to all the destinations that need it and dropped. Where destinations overlap,
    which value stays is unspecified. Sources must not change meanwhile, so a destination
    must not share memory with one.

    Pieces go straight into a NumPy destination, converted to its dtype as by assignment. A
    `LazyArray` destination is written once, from a buffer, when it is complete. Regions
    that share a chunk of their array therefore each rewrite it. `prefetch` and `executor`
    are those of `iter_values`.
    """
    given = [(plan_selection(selection), destination) for selection, destination in pairs]
    for position, (planned, destination) in enumerate(given):
        for name, (view, _) in planned._views.items():
            own = destination if planned._single else destination[name]
            if own.shape != view.shape:
                raise ValueError(
                    f"destination {position}{name and f' of {name!r}'} has shape {own.shape}, "
                    f"not {view.shape}"
                )
    return _iter_filled(given, prefetch, executor)


def _iter_filled(
    given: Sequence[tuple[SelectionPlan, Any]], prefetch: int, executor: Executor | None
) -> Generator[tuple[int, Any], None, None]:
    missing = [0] * len(given)
    needed: dict[Any, list[tuple[int, _Target, _Piece]]] = {}
    for position, _ in iter_by_chunk(planned for planned, _ in given):
        planned, destination = given[position]
        for name, (view, pieces) in planned._views.items():
            own = destination if planned._single else destination[name]
            target = _Target(view, own, len(pieces))
            missing[position] += len(pieces)
            for piece in pieces:
                needed.setdefault(piece.key, []).append((position, target, piece))
        if missing[position] == 0:
            yield position, destination
    blocks = _load((pieces[0][2] for pieces in needed.values()), prefetch, executor)
    try:
        for pieces in needed.values():
            block = next(blocks)
            for position, target, piece in pieces:
                target.place(piece, block)
                missing[position] -= 1
                if missing[position] == 0:
                    yield position, given[position][1]
            del block  # not while the next chunk is loaded
    finally:
        blocks.close()


def read_stacked(
    selections: Sequence[Selection], *, prefetch: int = 0, executor: Executor | None = None
) -> Any:
    """Read selections of one shape into one array, stacked along a new first axis.

    Mappings of views give a dictionary with one stacked array for each name. As with
    `numpy.ma.stack`, different dtypes are promoted, and masks are kept. The result is a masked
    array if any source is. Every chunk is loaded once, as by `iter_filled`.

    Examples
    --------
    >>> import numpy as np
    >>> view = LazyArray(np.arange(6)).with_parts((2,))
    >>> read_stacked([view[4:6], view[1:3]])
    array([[4, 5],
           [1, 2]])
    """
    samples = [plan_selection(selection) for selection in selections]
    stacked = {
        name: _stack_buffer([sample._views[name][0] for sample in samples])
        for name in samples[0]._views
    }
    rows = [{name: stacked[name][i, ...] for name in s._views} for i, s in enumerate(samples)]
    pairs = [(s, row[""] if s._single else row) for s, row in zip(samples, rows, strict=True)]
    for _ in iter_filled(pairs, prefetch=prefetch, executor=executor):
        pass
    return stacked[""] if samples[0]._single else stacked


def _stack_buffer(views: list[LazyArray]) -> Any:
    """An array for the stacked values of views, of their common dtype."""
    shape = (len(views), *views[0].shape)
    dtypes = list(dict.fromkeys(np.dtype(view.dtype) for view in views))
    dtype = dtypes[0] if len(dtypes) == 1 else np.result_type(*dtypes)
    if any(isinstance(view.array, np.ma.MaskedArray) for view in views):
        return np.ma.masked_all(shape, dtype)
    return np.empty(shape, dtype)
