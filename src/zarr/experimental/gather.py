"""Read many lazy views of zarr arrays in one call."""

from __future__ import annotations

from dataclasses import replace
from typing import TYPE_CHECKING, Any

import numpy as np

from zarr.abc.codec import GatherRead
from zarr.core.array import Array, AsyncArray, _get_chunk_spec
from zarr.core.buffer import default_buffer_prototype
from zarr.core.config import config as zarr_config
from zarr.core.sync import sync
from zarr.errors import ChunkNotFoundError, LazyIndexingDisabledError

if TYPE_CHECKING:
    from collections.abc import Sequence

    import numpy.typing as npt
    from zarr_indexing import IndexTransform, LazyArray

    from zarr.abc.codec import CodecPipeline

__all__ = ["gather", "gather_async"]

type _Reads = dict[tuple[int, ...], list[tuple[IndexTransform, npt.NDArray[Any]]]]


def gather(
    views: Sequence[LazyArray], *, out: Sequence[npt.NDArray[Any]] | None = None
) -> list[npt.NDArray[Any]]:
    """Read lazy views of zarr arrays together, one result per view.

    Each view is planned on its array's storage grid, and every stored chunk is
    fetched and decoded once however many views touch it. The reads of one
    array go to its codec pipeline in one
    [`read_gather`][zarr.abc.codec.CodecPipeline.read_gather] call. Each result
    equals `view.result()`.

    `out` gives a destination for each view, in the same order: a writable NumPy
    array of the view's shape, which can be a region of a larger one, such as one
    batch buffer shared by several arrays. Values are converted to its dtype as by
    assignment. A destination of the view's dtype that is C-contiguous lets a
    pipeline decode straight into it. Without `out`, new arrays are returned.

    Experimental: needs `zarr.config.set({"experimental_lazy_indexing": True})`.

    Examples
    --------
    Rows of a CSR matrix stored as `data`, `indices` and `indptr`, read as runs into
    one preallocated batch, with no per-element index:

    ```python
    from zarr_indexing import Intervals

    lo, hi = indptr[rows], indptr[rows + 1]
    nnz = int((hi - lo).sum())
    batch_data, batch_indices = np.empty(nnz, data.dtype), np.empty(nnz, indices.dtype)
    runs = Intervals(lo, hi)
    gather(
        [data.lazy.oindex[runs], indices.lazy.oindex[runs], X.lazy.oindex[Intervals(rows, rows + 1), :]],
        out=[batch_data, batch_indices, batch_x],
    )
    ```
    """
    return sync(gather_async(views, out=out))


async def gather_async(
    views: Sequence[LazyArray], *, out: Sequence[npt.NDArray[Any]] | None = None
) -> list[npt.NDArray[Any]]:
    """The asynchronous form of [`gather`][zarr.experimental.gather.gather]."""
    if not zarr_config.get("experimental_lazy_indexing"):
        raise LazyIndexingDisabledError(
            "gather is experimental and disabled by default. Enable it with "
            "zarr.config.set({'experimental_lazy_indexing': True}) or "
            "ZARR_EXPERIMENTAL_LAZY_INDEXING=True"
        )
    from zarr_indexing import plan_chunks
    from zarr_indexing.grid import dimension_grids_from_chunks

    if out is None:
        outs = [np.empty(view.shape, dtype=np.dtype(view.dtype)) for view in views]
    else:
        outs = list(out)
        if len(outs) != len(views):
            raise ValueError(f"out has {len(outs)} destinations for {len(views)} views")
        for position, (view, destination) in enumerate(zip(views, outs, strict=True)):
            if not isinstance(destination, np.ndarray):
                raise TypeError(
                    f"destination {position} is a {type(destination).__name__}, not a NumPy array"
                )
            if destination.shape != tuple(view.shape):
                raise ValueError(
                    f"destination {position} has shape {destination.shape}, not {tuple(view.shape)}"
                )
            if not destination.flags.writeable:
                raise ValueError(f"destination {position} is read-only")
    arrays: dict[int, tuple[AsyncArray[Any], list[GatherRead]]] = {}
    for view, destination in zip(views, outs, strict=True):
        array = view.array
        if not isinstance(array, Array):
            raise TypeError(f"gather reads views of zarr arrays, got one of {type(array).__name__}")
        if destination.size == 0:
            continue
        grids = dimension_grids_from_chunks(array.write_chunk_sizes, array.shape)
        partition = plan_chunks(view.transform, grids).partition()
        source = array.async_array
        arrays.setdefault(id(source), (source, []))[1].append(
            GatherRead(view, partition, destination)
        )
    for source, reads in arrays.values():
        await source.codec_pipeline.read_gather(source, reads)
    return outs


async def _read_lowered(
    pipeline: CodecPipeline, source: AsyncArray[Any], reads: Sequence[GatherRead]
) -> None:
    """`CodecPipeline.read_gather`'s default: one request per stored chunk, with every read it serves."""
    chunks: _Reads = {}
    scattered: list[tuple[npt.NDArray[Any], tuple[Any, ...], npt.NDArray[Any]]] = []
    for read in reads:
        out = read.out
        for part in read.view.with_parts_per_axis(source.write_chunk_sizes).parts():
            selection = part.out_selection
            if all(isinstance(s, slice) for s in selection):
                destination = out if len(selection) == 0 else out[selection]
            else:
                destination = np.empty(part.view.shape, dtype=out.dtype)
                scattered.append((out, selection, destination))
            chunks.setdefault(part.base_coords, []).append(
                (part.projection.chunk_transform, destination)
            )
    await _read(pipeline, source, chunks)
    for out, selection, values in scattered:
        out[selection] = values


async def _read(pipeline: CodecPipeline, source: AsyncArray[Any], reads: _Reads) -> None:
    """Send one array's per-chunk reads to the pipeline's per-chunk path."""
    metadata = source.metadata
    config = source.config
    if metadata.zarr_format == 2:
        config = replace(config, order=metadata.order)
    prototype = default_buffer_prototype()
    coords = list(reads)
    results = await pipeline._read_gather_chunks(
        [
            (
                source.store_path / metadata.encode_chunk_key(chunk),
                _get_chunk_spec(metadata, source._chunk_grid, chunk, config, prototype),
                reads[chunk],
            )
            for chunk in coords
        ]
    )
    if config.read_missing_chunks is False:
        missing = [
            metadata.encode_chunk_key(chunk)
            for chunk, result in zip(coords, results, strict=True)
            if result["status"] == "missing"
        ]
        if missing:
            raise ChunkNotFoundError(
                f"{len(missing)} chunk(s) not found in store '{source.store_path}': "
                + ", ".join(missing)
            )
