"""Execute one lazy Zarr selection on the current event loop."""

from __future__ import annotations

from dataclasses import replace
from functools import partial
from itertools import chain, islice
from typing import TYPE_CHECKING, Any

import numpy as np

from zarr.core.array import _get_chunk_spec
from zarr.core.buffer import default_buffer_prototype
from zarr.core.chunk_utils import fill_value_or_default
from zarr.core.codec_pipeline import (
    FusedCodecPipeline,
    _read_via_pipeline,
    _resolve_max_workers,
    _single_reader,
)
from zarr.core.common import concurrent_foreach
from zarr.core.config import config as zarr_config
from zarr.errors import ChunkNotFoundError

if TYPE_CHECKING:
    import numpy.typing as npt
    from zarr_indexing import ChunkPlan, LazyArray
    from zarr_indexing.iteration import ChunkRead

    from zarr.core.array import AsyncArray


async def _execute(
    source: AsyncArray[Any], request: LazyArray | ChunkPlan, out: npt.NDArray[Any]
) -> None:
    """Stream storage chunk projections through the configured codec pipeline."""
    from zarr_indexing import ChunkPlan, dimension_grids_from_chunks, plan_chunks
    from zarr_indexing.iteration import iter_chunk_reads

    if not out.size:
        return
    grid = source._chunk_grid
    chunks = grid.chunk_shape if grid.is_regular else grid.chunk_sizes
    grids = dimension_grids_from_chunks(chunks, source.shape)
    if isinstance(request, ChunkPlan) and request.dimension_grids == grids:
        plan = request
    else:
        plan = plan_chunks(request.transform, grids)

    metadata = source.metadata
    config = source.config
    if metadata.zarr_format == 2:
        config = replace(config, order=metadata.order)
    prototype = default_buffer_prototype()
    pipeline = source.codec_pipeline
    read = _single_reader(pipeline) or partial(_read_via_pipeline, pipeline)

    async def read_piece(piece: ChunkRead) -> None:
        key = metadata.encode_chunk_key(piece.chunk_coords)
        spec = _get_chunk_spec(metadata, grid, piece.chunk_coords, config, prototype)
        block = await read(source.store_path / key, piece.crop, spec)
        if block is None:
            if not config.read_missing_chunks:
                raise ChunkNotFoundError(f"Chunk {key} not found in store '{source.store_path}'")
            shape = tuple(s.stop - s.start for s in piece.crop)
            fill = np.full((), fill_value_or_default(spec), dtype=spec.dtype.to_native_dtype())
            values = np.broadcast_to(fill, shape)
        else:
            values = block.as_numpy_array()
        piece.place(values, out)

    limit = zarr_config.get("async.concurrency") or 1000
    if type(pipeline) is FusedCodecPipeline:
        limit = min(limit, _resolve_max_workers())
    pieces = iter_chunk_reads(plan.partition())
    initial = list(islice(pieces, limit))
    if initial:
        await concurrent_foreach(((p,) for p in chain(initial, pieces)), read_piece, len(initial))
