"""Default codec pipeline execution for experimental batched reads."""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import replace
from functools import partial
from itertools import batched, chain, count, islice
from math import prod
from typing import TYPE_CHECKING, Any

import numpy as np

from zarr.core.array import _get_chunk_spec
from zarr.core.buffer import default_buffer_prototype, numpy_buffer_prototype
from zarr.core.chunk_utils import fill_value_or_default
from zarr.core.codec_pipeline import (
    FusedCodecPipeline,
    _read_via_pipeline,
    _sharding_codec,
    _single_reader,
)
from zarr.core.common import ceildiv_int
from zarr.errors import ChunkNotFoundError

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable, Iterator

    import numpy.typing as npt
    from zarr_indexing import ChunkPlan, DimensionGridLike, LazyArray
    from zarr_indexing.iteration import ChunkRead

    from zarr.abc.codec import CodecPipeline
    from zarr.codecs.sharding import ShardingCodec
    from zarr.core.array import AsyncArray
    from zarr.core.array_spec import ArraySpec
    from zarr.core.buffer import NDBuffer
    from zarr.core.common import ChunkCoords


type _Job = Callable[[], Awaitable[None]]


def _place(
    block: NDBuffer | None,
    piece: ChunkRead,
    out: npt.NDArray[Any],
    spec: ArraySpec,
    *,
    whole: bool = False,
) -> None:
    if block is None:
        shape = tuple(s.stop - s.start for s in piece.crop)
        fill = np.full((), fill_value_or_default(spec), dtype=spec.dtype.to_native_dtype())
        values = np.broadcast_to(fill, shape)
    else:
        values = block.as_numpy_array()
        if whole and piece.crop:
            values = values[piece.crop]
    piece.place(values, out)


def _interleave[T](queues: Iterable[Iterator[T]]) -> Iterator[T]:
    """Take one job per active source or shard, retiring exhausted queues."""
    active = deque(queues)
    while active:
        jobs = active.popleft()
        job = next(jobs, None)
        if job is not None:
            active.append(jobs)
            yield job


def _schedule(groups: Iterable[Iterator[_Job]], limit: int) -> Iterator[_Job]:
    """Start independent fetches before sharing a shard among spare workers."""
    for window in batched(groups, limit):
        yield from _interleave(window)


def _chunk_jobs(
    pipeline: CodecPipeline,
    source: AsyncArray[Any],
    request: LazyArray | ChunkPlan,
    out: npt.NDArray[Any],
    limit: int,
) -> Iterator[Iterator[_Job]]:
    from zarr_indexing import ChunkPlan, IndexTransform, dimension_grids_from_chunks, plan_chunks
    from zarr_indexing.iteration import iter_chunk_reads

    from zarr.codecs.sharding import _shard_batches

    sharding = _sharding_codec(pipeline)
    grid = source._chunk_grid
    # Bulk assembly saves per-chunk planning for densely tiled raw shards.
    # Small shards cost less to place directly than to copy through a temporary.
    transform = request.transform
    if (
        sharding is not None
        and sharding._is_raw_shard
        and grid.is_regular
        and prod(grid.chunk_shape) >= 128 * prod(sharding.chunk_shape)
        and out.shape == source.shape
        and not any(transform.domain.inclusive_min)
        and transform == IndexTransform.identity(transform.domain)
    ):
        sharding = None
    parents: tuple[ShardingCodec, ...] = ()
    if sharding is None:
        read_single = _single_reader(pipeline) or partial(_read_via_pipeline, pipeline)
        grids: tuple[DimensionGridLike, ...] = grid.dimensions
    else:
        sharding, parents = sharding._leaf_grid()
        grids = dimension_grids_from_chunks(sharding.chunk_shape, source.shape)

    metadata = source.metadata
    config = source.config
    if metadata.zarr_format == 2:
        config = replace(config, order=metadata.order)
    prototype = default_buffer_prototype()
    # Raw in-memory reads can finish without ever suspending.
    placements = count(1)
    if isinstance(request, ChunkPlan) and request.dimension_grids == grids:
        plan = request
    else:
        plan = plan_chunks(transform, grids)
    partition = plan.partition()
    pieces = iter_chunk_reads(partition)
    batch_size = max(1, ceildiv_int(len(partition), limit))

    # Lend workers released by sparse or absent shards. Giving every dense shard
    # a full pool would submit many redundant decode jobs.
    spare = 0

    def jobs(coords: tuple[int, ...], groups: dict[tuple[int, ...], ChunkRead]) -> Iterator[_Job]:
        nonlocal spare
        key = metadata.encode_chunk_key(coords)
        spec = _get_chunk_spec(metadata, grid, coords, config, prototype)
        getter = source.store_path / key

        def check_missing() -> None:
            if not config.read_missing_chunks:
                raise ChunkNotFoundError(f"Chunk {key} not found in store '{source.store_path}'")

        if sharding is not None:
            crops = (
                None
                if spec.prototype == numpy_buffer_prototype()
                and (
                    sharding._can_decode_whole_chunks
                    # Match eager Fused: only known inner codecs can crop before decode.
                    or (
                        type(pipeline) is FusedCodecPipeline and pipeline.sync_transform is not None
                    )
                )
                and sharding._partial_inner_codec(spec) is None
                else {c: targets.crop for c, targets in groups.items()}
            )
            # Only native raw reads stream slices without retaining a decoded list.
            workers = 1
            if crops is not None or not sharding._is_raw_shard:
                # A narrow slice still decodes full chunks. Limit each job to
                # about 8 MiB of fixed-size output or one larger chunk.
                chunk_bytes = prod(sharding.chunk_shape) * source.dtype.itemsize
                per_job = max(1, (8 << 20) // max(1, chunk_bytes))
                workers = ceildiv_int(len(groups), min(batch_size, per_job))
            read = sharding._chunk_reader(getter, spec, set(groups), workers, crops, parents)

            sparse = False

            async def inner_job(batch: Iterator[ChunkCoords]) -> None:
                nonlocal sparse, spare
                blocks = await read(batch)
                if blocks is None:
                    check_missing()
                    blocks = ((c, None) for c in batch)
                for inner_coord, block in blocks:
                    if block is None:
                        sparse = True
                    _place(
                        block,
                        groups[inner_coord],
                        out,
                        spec,
                        whole=crops is None,
                    )
                    if next(placements) % 128 == 0:
                        await asyncio.sleep(0)

                if sparse:
                    spare += 1

            capacity = (
                workers
                if crops is not None or sharding._is_raw_shard
                else max(workers, min(limit, len(groups)))
            )
            for i, batch in enumerate(_shard_batches(groups, capacity)):
                if i >= workers:
                    if sparse or not spare:
                        break
                    spare -= 1
                yield partial(inner_job, batch)
            return
        target = groups[()]

        async def regular_job() -> None:
            block = await read_single(getter, target.crop, spec)
            if block is None:
                check_missing()
            _place(block, target, out, spec)
            if next(placements) % 128 == 0:
                await asyncio.sleep(0)

        yield regular_job

    if sharding is None:
        # Prime one worker pool, then batch projection work for point reads.
        initial = tuple(islice(pieces, limit))
        for piece in chain(initial, chain.from_iterable(batched(pieces, 128))):
            yield jobs(piece.chunk_coords, {(): piece})
        return

    # For long independent axes dispatch each shard as soon as its last
    # requested leaf is seen. Small plans fit in one projection batch.
    ends: list[dict[int, int]] = []
    if len(partition) > 128 and not partition.joint_sets:
        for dim, axis in zip(grid.dimensions, partition.sets, strict=True):
            outer = dim.indices_to_chunks(axis.chunk_start)
            ends.append(dict(zip(outer.tolist(), axis.chunk.tolist(), strict=True)))

    chunks: dict[tuple[int, ...], dict[tuple[int, ...], ChunkRead]] = {}
    for piece in pieces:
        coords, inner = sharding._shard_coords(piece.chunk_coords, grid)
        chunks.setdefault(coords, {})[inner] = piece
        if ends and all(
            end[o] == i for end, o, i in zip(ends, coords, piece.chunk_coords, strict=True)
        ):
            yield jobs(coords, chunks.pop(coords))

    for coord, groups in chunks.items():
        yield jobs(coord, groups)
