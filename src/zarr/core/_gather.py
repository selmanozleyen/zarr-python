"""Default codec pipeline execution for experimental batched reads."""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np

from zarr.abc.codec import ArrayBytesCodec, BaseCodec
from zarr.codecs.bytes import BytesCodec
from zarr.codecs.sharding import ShardingCodec
from zarr.core.array import _get_chunk_spec
from zarr.core.buffer import default_buffer_prototype
from zarr.core.chunk_utils import fill_value_or_default
from zarr.core.codec_pipeline import AsyncChunkTransform, BatchedCodecPipeline, FusedCodecPipeline
from zarr.core.common import concurrent_foreach
from zarr.errors import ChunkNotFoundError

if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    import numpy.typing as npt
    from zarr_indexing import IndexTransform, LazyArray
    from zarr_indexing.iteration import ChunkRead  # type: ignore[import-not-found,unused-ignore]

    from zarr.abc.codec import CodecPipeline
    from zarr.core.array import AsyncArray
    from zarr.core.array_spec import ArraySpec
    from zarr.core.buffer import NDBuffer
    from zarr.experimental.gather import GatherRead


type _Crop = ChunkRead | _LegacyRead
type _Destination = tuple[_Crop, npt.NDArray[Any]]
type _Pieces = Iterator[_Destination]


@dataclass(slots=True)
class _LegacyRead:
    chunk_coords: tuple[int, ...]
    crop: tuple[slice, ...]
    selection: tuple[Any, ...]
    transform: IndexTransform

    def place(self, block: Any, out: Any) -> None:
        from zarr_indexing import ReadContext, numpy_reader

        result = np.empty(self.transform.domain.shape, dtype=out.dtype)
        numpy_reader.read_into(block, ReadContext(self.transform), result)
        out[(*self.selection, ...)] = result


def _legacy_pieces(
    source: AsyncArray[Any],
    inner: tuple[int, ...] | None,
    pairs: Sequence[tuple[LazyArray, npt.NDArray[Any]]],
) -> _Pieces:
    """Adapt 0.3 projections until the lazy extra can require iter_chunk_reads."""
    grid = source._chunk_grid
    for view, dest in pairs:
        if inner is not None or grid.is_regular:
            view = view.with_parts(inner if inner is not None else grid.chunk_shape)
        else:
            view = view.with_parts_per_axis(grid.chunk_sizes)
        for part in view.parts():
            box = part.view.bounding_box()
            if box is None:
                continue
            crop = tuple(
                slice(a - start, b - start)
                for (a, b), (start, _) in zip(box, part.box, strict=True)
            )
            transform = part.projection.chunk_transform.translate(tuple(-s.start for s in crop))
            yield _LegacyRead(part.base_coords, crop, part.out_selection, transform), dest


def _decoder(pipeline: CodecPipeline) -> ArrayBytesCodec | AsyncChunkTransform | None:
    """Use single-chunk decoding only when it preserves pipeline and codec overrides."""
    if type(pipeline) is BatchedCodecPipeline or type(pipeline) is FusedCodecPipeline:
        if pipeline.supports_partial_decode:
            return pipeline.array_bytes_codec
        if all(type(c).decode is BaseCodec.decode for c in pipeline):
            return AsyncChunkTransform(codecs=tuple(pipeline))
    return None


async def _read_legacy(
    source: AsyncArray[Any], pairs: Sequence[tuple[LazyArray, npt.NDArray[Any]]], limit: int
) -> None:
    pipeline = source.codec_pipeline
    decoder = _decoder(pipeline)
    inner = decoder.chunk_shape if type(decoder) is ShardingCodec else None
    await _read_chunks(pipeline, decoder, source, _legacy_pieces(source, inner, pairs), limit)


async def _read_array(
    pipeline: CodecPipeline, source: AsyncArray[Any], reads: Sequence[GatherRead], limit: int
) -> None:
    from zarr_indexing import dimension_grids_from_chunks, plan_chunks
    from zarr_indexing.iteration import iter_chunk_reads  # type: ignore[import-not-found,unused-ignore]

    decoder = _decoder(pipeline)
    # ChunkPlan is lazy. Materialize only the partition that will be decoded.
    grids = (
        dimension_grids_from_chunks(decoder.chunk_shape, source.shape)
        if type(decoder) is ShardingCodec
        else None
    )

    def pieces() -> _Pieces:
        for read in reads:
            plan = read.plan if grids is None else plan_chunks(read.plan.transform, grids)
            for piece in iter_chunk_reads(plan.partition()):
                yield piece, read.out

    await _read_chunks(pipeline, decoder, source, pieces(), limit)


def _place(
    block: NDBuffer | None,
    targets: list[_Destination],
    spec: ArraySpec,
    box: tuple[slice, ...] | None = None,
) -> None:
    """Place a whole or partially decoded chunk into each requesting view."""
    values = None if block is None else block.as_numpy_array()
    for piece, dest in targets:
        if values is None:
            shape = tuple(s.stop - s.start for s in piece.crop)
            part = np.full(shape, fill_value_or_default(spec), dtype=spec.dtype.to_native_dtype())
        elif box is None:
            part = values[piece.crop]
        elif box == piece.crop:
            part = values
        else:
            region = tuple(
                slice(s.start - x.start, s.stop - x.start)
                for s, x in zip(piece.crop, box, strict=True)
            )
            part = values[region]
        piece.place(part, dest)


async def _read_chunks(
    pipeline: CodecPipeline,
    decoder: ArrayBytesCodec | AsyncChunkTransform | None,
    source: AsyncArray[Any],
    pieces: _Pieces,
    limit: int,
) -> None:
    """Group placements by storage key and schedule one worker per active key."""
    metadata = source.metadata
    config = source.config
    if metadata.zarr_format == 2:
        config = replace(config, order=metadata.order)
    prototype = default_buffer_prototype()
    grid = source._chunk_grid
    chunks: dict[tuple[int, ...], dict[tuple[int, ...], list[_Destination]]] = {}
    for piece, out in pieces:
        if type(decoder) is ShardingCodec:
            coords, inner = decoder._shard_coords(piece.chunk_coords, grid)
        else:
            coords, inner = piece.chunk_coords, ()
        chunks.setdefault(coords, {}).setdefault(inner, []).append((piece, out))

    async def read_chunk(coords: tuple[int, ...]) -> None:
        groups = chunks[coords]
        key = metadata.encode_chunk_key(coords)
        spec = _get_chunk_spec(metadata, grid, coords, config, prototype)
        getter = source.store_path / key

        def check_missing() -> None:
            if not config.read_missing_chunks:
                raise ChunkNotFoundError(f"Chunk {key} not found in store '{source.store_path}'")

        if type(decoder) is ShardingCodec:
            blocks = await decoder._decode_chunks(getter, spec, set(groups))
            if blocks is None:
                check_missing()
            for inner, targets in groups.items():
                # Missing inner chunks of a present shard always fill.
                _place(None if blocks is None else blocks[inner], targets, spec)
            return
        requests = groups[()]
        box = requests[0][0].crop
        if len(requests) > 1:
            box = tuple(
                slice(
                    min(p.crop[d].start for p, _ in requests),
                    max(p.crop[d].stop for p, _ in requests),
                )
                for d in range(len(coords))
            )
        shape = tuple(s.stop - s.start for s in box)
        if isinstance(decoder, AsyncChunkTransform):
            buf = await getter.get(prototype=prototype)
            block = None if buf is None else (await decoder.decode_chunk(buf, spec))[box]
        elif type(decoder) is BytesCodec:
            block = await decoder._decode_partial_single(getter, box, spec)
        else:
            block = prototype.nd_buffer.empty(
                shape=shape, dtype=spec.dtype.to_native_dtype(), order=spec.order
            )
            results = await pipeline.read(
                [(getter, spec, box, (slice(None),) * len(box), shape == spec.shape)], block
            )
            if not config.read_missing_chunks and results and results[0]["status"] == "missing":
                block = None
        if block is None:
            check_missing()
        _place(block, requests, spec, box)

    await concurrent_foreach(((coord,) for coord in chunks), read_chunk, min(limit, len(chunks)))
