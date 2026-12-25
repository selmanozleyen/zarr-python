"""Default codec pipeline execution for experimental batched reads."""

from __future__ import annotations

import asyncio
from collections import deque
from dataclasses import replace
from functools import partial
from itertools import batched, chain, count, islice
from math import prod
from threading import Event
from typing import TYPE_CHECKING, Any

import numpy as np

from zarr.core.array import _get_chunk_spec, _regular_chunk_spec
from zarr.core.buffer import default_buffer_prototype, numpy_buffer_prototype
from zarr.core.chunk_utils import fill_value_or_default
from zarr.core.codec_pipeline import (
    FusedCodecPipeline,
    _read_job,
    _read_many,
    _read_via_pipeline,
    _resolve_max_workers,
    _sharding_codec,
    _single_reader,
)
from zarr.core.common import ceildiv_int
from zarr.core.config import config as zarr_config
from zarr.errors import ChunkNotFoundError

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator, Sequence

    import numpy.typing as npt
    from zarr_indexing import ChunkPlan, DimensionGridLike, LazyArray
    from zarr_indexing.iteration import ChunkRead

    from zarr.abc.codec import CodecPipeline
    from zarr.codecs.sharding import ShardingCodec
    from zarr.core.array import AsyncArray
    from zarr.core.array_spec import ArraySpec
    from zarr.core.buffer import NDBuffer
    from zarr.core.codec_pipeline import _ReadJob
    from zarr.core.common import ChunkCoords


type _Read = tuple[LazyArray | ChunkPlan, npt.NDArray[Any]]
type _Destination = tuple[ChunkRead, npt.NDArray[Any]]


def _bounding_box(requests: list[_Destination]) -> tuple[slice, ...]:
    box = requests[0][0].crop
    if len(requests) == 1:
        return box
    return tuple(
        slice(min(p.crop[d].start for p, _ in requests), max(p.crop[d].stop for p, _ in requests))
        for d in range(len(box))
    )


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
            fill = np.full((), fill_value_or_default(spec), dtype=spec.dtype.to_native_dtype())
            part = np.broadcast_to(fill, shape)
        elif box is None:
            part = values[piece.crop] if piece.crop else values
        elif box == piece.crop:
            part = values
        else:
            region = tuple(
                slice(s.start - x.start, s.stop - x.start)
                for s, x in zip(piece.crop, box, strict=True)
            )
            part = values[region]
        piece.place(part, dest)


async def _read_views(
    requests: Iterable[tuple[AsyncArray[Any], LazyArray | ChunkPlan, npt.NDArray[Any]]],
) -> None:
    """Schedule validated views with one worker budget for the entire read."""
    from zarr.codecs.sharding import _chunk_stop

    stop = Event()
    jobs, limit = _plan_views(requests, stop)
    token = _chunk_stop.set(stop)
    try:
        await _read_many(jobs, limit, stop=stop)
    finally:
        stop.set()
        _chunk_stop.reset(token)


def _plan_views(
    requests: Iterable[tuple[AsyncArray[Any], LazyArray | ChunkPlan, npt.NDArray[Any]]],
    stop: Event,
) -> tuple[Iterator[_ReadJob], int]:
    arrays: dict[int, tuple[AsyncArray[Any], list[_Read]]] = {}
    for source, request, out in requests:
        if out.size:
            arrays.setdefault(id(source), (source, []))[1].append((request, out))

    limit = zarr_config.get("async.concurrency") or 1000
    queues: list[Iterator[Iterator[_ReadJob]]] = []
    fused: list[Iterator[Iterator[_ReadJob]]] = []
    workers = limit
    single_source = len(arrays) == 1
    for source, reads in arrays.values():
        pipeline = source.codec_pipeline
        if type(pipeline) is FusedCodecPipeline:
            if not fused:
                workers = min(limit, _resolve_max_workers())
            fused.append(_chunk_jobs(pipeline, source, reads, workers, single_source=single_source))
        else:
            queues.append(_chunk_jobs(pipeline, source, reads, limit, single_source=single_source))

    pending: Iterator[_ReadJob]
    if not queues:
        limit = workers
    if workers < limit:
        # Keep capacity for other pipelines while the Fused workers are busy.
        fused_jobs = _schedule(_interleave(fused), workers)

        async def run_fused(first: _ReadJob) -> None:
            for i, job in enumerate(chain((first,), fused_jobs), 1):
                if stop.is_set():
                    return
                await job()
                if i % 128 == 0:
                    await asyncio.sleep(0)

        capped = (partial(run_fused, first) for first in islice(fused_jobs, workers))
        pending = chain(capped, _schedule(_interleave(queues), limit))
    else:
        queues.extend(fused)
        pending = _schedule(_interleave(queues), limit)
    return pending, limit


def _interleave[T](queues: Iterable[Iterator[T]]) -> Iterator[T]:
    """Take one job per active source or shard, retiring exhausted queues."""
    active = deque(queues)
    while active:
        jobs = active.popleft()
        job = next(jobs, None)
        if job is not None:
            active.append(jobs)
            yield job


def _schedule(groups: Iterable[Iterator[_ReadJob]], limit: int) -> Iterator[_ReadJob]:
    """Start independent fetches before sharing a shard among spare workers."""
    for window in batched(groups, limit):
        yield from _interleave(window)


def _chunk_jobs(
    pipeline: CodecPipeline,
    source: AsyncArray[Any],
    reads: Sequence[_Read],
    limit: int,
    *,
    single_source: bool,
) -> Iterator[Iterator[_ReadJob]]:
    from zarr_indexing import ChunkPlan, IndexTransform, dimension_grids_from_chunks, plan_chunks
    from zarr_indexing.iteration import iter_chunk_reads

    from zarr.codecs.sharding import _shard_batches

    # Custom buffers rely on the outer pipeline for decoder and crop ordering.
    prototype = default_buffer_prototype()
    sharding = _sharding_codec(pipeline) if prototype == numpy_buffer_prototype() else None
    grid = source._chunk_grid
    # Bulk assembly saves per-chunk planning for densely tiled raw shards.
    # Small shards cost less to place directly than to copy through a temporary.
    transform = reads[0][0].transform
    if (
        sharding is not None
        and sharding._is_raw_shard
        and grid.is_regular
        and prod(grid.chunk_shape) >= 128 * prod(sharding.chunk_shape)
        and len(reads) == 1
        and reads[0][1].shape == source.shape
        and not any(transform.domain.inclusive_min)
        and transform == IndexTransform.identity(transform.domain)
    ):
        sharding = None
    parents: tuple[ShardingCodec, ...] = ()
    if sharding is not None:
        sharding, parents = sharding._leaf_grid()
    if sharding is None:
        read_single = _single_reader(pipeline) or partial(_read_via_pipeline, pipeline)
        grids: tuple[DimensionGridLike, ...] = grid.dimensions
    else:
        grids = dimension_grids_from_chunks(sharding.chunk_shape, source.shape)

    metadata = source.metadata
    config = source.config
    if metadata.zarr_format == 2:
        config = replace(config, order=metadata.order)
    regular_spec = _regular_chunk_spec(metadata, grid, config, prototype)
    # Raw in-memory reads can finish without ever suspending.
    placements = count(1)
    batch_size = 1

    # Lend workers released by sparse or absent shards. Giving every dense shard
    # a full pool would submit many redundant decode jobs.
    spare = 0

    def jobs(
        coords: tuple[int, ...], groups: dict[tuple[int, ...], list[_Destination]]
    ) -> Iterator[_ReadJob]:
        nonlocal spare
        key = metadata.encode_chunk_key(coords)
        spec = regular_spec or _get_chunk_spec(metadata, grid, coords, config, prototype)
        getter = source.store_path / key

        def check_missing() -> None:
            if not config.read_missing_chunks:
                raise ChunkNotFoundError(f"Chunk {key} not found in store '{source.store_path}'")

        if sharding is not None:
            crops = (
                None
                if (
                    sharding._can_decode_whole_chunks
                    # Match eager Fused: only known inner codecs can crop before decode.
                    or (
                        type(pipeline) is FusedCodecPipeline and pipeline.sync_transform is not None
                    )
                )
                and sharding._partial_inner_codec(spec) is None
                else {c: _bounding_box(targets) for c, targets in groups.items()}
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
                        spec,
                        None if crops is None else crops[inner_coord],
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
                    # Reserve work before borrowing a worker. Another worker
                    # may already have drained this shard's shared queue.
                    first = next(batch, None)
                    if first is None:
                        break
                    batch = chain((first,), batch)
                    spare -= 1
                yield partial(inner_job, batch)
            return
        requests = groups[()]
        box = _bounding_box(requests)

        def place(block: NDBuffer | None) -> None:
            if block is None:
                check_missing()
            _place(block, requests, spec, box)

        yield _read_job(read_single, getter, box, spec, place)

    chunks: dict[tuple[int, ...], dict[tuple[int, ...], list[_Destination]]] = {}
    for request, out in reads:
        # Logical parts can differ from physical chunks, especially inside shards.
        if isinstance(request, ChunkPlan) and request.dimension_grids == grids:
            plan = request
        else:
            plan = plan_chunks(request.transform, grids)
        partition = plan.partition()
        pieces = iter_chunk_reads(partition)
        if sharding is None and len(reads) == 1:
            # Batch point projections, but let multiple sources share the
            # initial window instead of priming a full pool for each one.
            initial: Iterable[ChunkRead] = islice(pieces, limit)
            if single_source:
                initial = tuple(initial)
            for piece in chain(initial, chain.from_iterable(batched(pieces, 128))):
                yield jobs(piece.chunk_coords, {(): [(piece, out)]})
            return
        # Independent axes visit each shard's last requested leaf in row-major
        # order. Dispatch that shard immediately, even for disjoint intervals.
        ends: list[dict[int, int]] = []
        if (
            sharding is not None
            and len(reads) == 1
            and len(partition) > 128
            and not partition.joint_sets
        ):
            batch_size = max(1, ceildiv_int(len(partition), limit))
            for dim, axis in zip(grid.dimensions, partition.sets, strict=True):
                outer = dim.indices_to_chunks(axis.chunk_start)
                ends.append(dict(zip(outer.tolist(), axis.chunk.tolist(), strict=True)))

        for piece in pieces:
            if sharding is not None:
                coords, inner = sharding._shard_coords(piece.chunk_coords, grid)
            else:
                coords, inner = piece.chunk_coords, ()
            chunks.setdefault(coords, {}).setdefault(inner, []).append((piece, out))
            if ends and all(
                end[o] == i for end, o, i in zip(ends, coords, piece.chunk_coords, strict=True)
            ):
                yield jobs(coords, chunks.pop(coords))

    # Joint point coordinates and multiple views may revisit a shard.
    if sharding is not None and chunks:
        batch_size = max(1, ceildiv_int(sum(map(len, chunks.values())), limit))
    for coord, groups in chunks.items():
        yield jobs(coord, groups)
