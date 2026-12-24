"""Default codec pipeline execution for experimental batched reads."""

from __future__ import annotations

from collections import deque
from dataclasses import replace
from functools import partial
from itertools import batched, chain, islice
from math import prod
from typing import TYPE_CHECKING, Any

import numpy as np

from zarr.core.array import _get_chunk_spec
from zarr.core.buffer import default_buffer_prototype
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
    from collections.abc import Awaitable, Callable, Iterable, Iterator, Sequence

    import numpy.typing as npt
    from zarr_indexing import ChunkPlan, LazyArray
    from zarr_indexing.iteration import ChunkRead

    from zarr.abc.codec import CodecPipeline
    from zarr.codecs.sharding import ShardingCodec
    from zarr.core.array import AsyncArray
    from zarr.core.array_spec import ArraySpec
    from zarr.core.buffer import NDBuffer


type _Read = tuple[LazyArray | ChunkPlan, npt.NDArray[Any]]
type _Destination = tuple[ChunkRead, npt.NDArray[Any]]


type _Job = Callable[[], Awaitable[None]]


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


def _interleave[T](queues: Iterable[Iterator[T]]) -> Iterator[T]:
    """Take one job per active source or shard, retiring exhausted queues."""
    active = deque(queues)
    while active:
        jobs = active.popleft()
        job = next(jobs, None)
        if job is not None:
            active.append(jobs)
            yield job


def _chunk_jobs(
    pipeline: CodecPipeline,
    source: AsyncArray[Any],
    reads: Sequence[_Read],
    limit: int,
    *,
    single_source: bool,
) -> Iterator[_Job | Iterator[_Job]]:
    from zarr_indexing import ChunkPlan, IndexTransform, dimension_grids_from_chunks, plan_chunks
    from zarr_indexing.iteration import iter_chunk_reads

    sharding = _sharding_codec(pipeline)
    grid = source._chunk_grid
    # Bulk assembly saves per-chunk planning for densely tiled raw shards.
    # Small shards cost less to place directly than to copy through a temporary.
    transform = reads[0][0].transform
    if (
        sharding is not None
        and type(pipeline) is FusedCodecPipeline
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
        chunk_sizes = grid.chunk_shape if grid.is_regular else grid.chunk_sizes
    else:
        chunk_sizes = sharding.chunk_shape
    grids = dimension_grids_from_chunks(chunk_sizes, source.shape)

    metadata = source.metadata
    config = source.config
    if metadata.zarr_format == 2:
        config = replace(config, order=metadata.order)
    prototype = default_buffer_prototype()
    batch_size = 1

    def jobs(
        coords: tuple[int, ...], groups: dict[tuple[int, ...], list[_Destination]]
    ) -> _Job | Iterator[_Job]:
        key = metadata.encode_chunk_key(coords)
        spec = _get_chunk_spec(metadata, grid, coords, config, prototype)
        getter = source.store_path / key

        def check_missing() -> None:
            if not config.read_missing_chunks:
                raise ChunkNotFoundError(f"Chunk {key} not found in store '{source.store_path}'")

        if sharding is not None:
            crops = (
                None
                if sharding._can_decode_whole_chunks and sharding._partial_inner_codec(spec) is None
                else {c: _bounding_box(targets) for c, targets in groups.items()}
            )
            read = sharding._chunk_reader(getter, spec, set(groups), crops, parents)

            async def inner_job(batch: tuple[tuple[int, ...], ...]) -> None:
                blocks = await read(batch)
                if blocks is None:
                    check_missing()
                for i, inner_coord in enumerate(batch):
                    _place(
                        None if blocks is None else blocks[i],
                        groups[inner_coord],
                        spec,
                        None if crops is None else crops[inner_coord],
                    )

            # Raw inner chunks need only slicing. Keep a single job per fetch.
            if sharding._is_raw_shard or len(groups) <= batch_size:
                return partial(inner_job, tuple(groups))
            return (partial(inner_job, batch) for batch in batched(groups, batch_size))
        requests = groups[()]
        box = _bounding_box(requests)

        async def regular_job() -> None:
            block = await read_single(getter, box, spec)
            if block is None:
                check_missing()
            _place(block, requests, spec, box)

        return regular_job

    chunks: dict[tuple[int, ...], dict[tuple[int, ...], list[_Destination]]] = {}
    for request, out in reads:
        # Logical parts can differ from physical chunks, especially inside shards.
        if isinstance(request, ChunkPlan) and request.dimension_grids == grids:
            plan = request
        else:
            plan = plan_chunks(request.transform, grids)
        pieces = iter_chunk_reads(plan.partition())
        if sharding is None and len(reads) == 1:
            # Batch point projections, but let multiple sources share the
            # initial window instead of priming a full pool for each one.
            initial: Iterable[ChunkRead] = islice(pieces, limit)
            if single_source:
                initial = tuple(initial)
            for piece in chain(initial, chain.from_iterable(batched(pieces, 128))):
                yield jobs(piece.chunk_coords, {(): [(piece, out)]})
            return
        for piece in pieces:
            if sharding is not None:
                coords, inner = sharding._shard_coords(piece.chunk_coords, grid)
            else:
                coords, inner = piece.chunk_coords, ()
            chunks.setdefault(coords, {}).setdefault(inner, []).append((piece, out))

    # Split large shards into independent decode jobs. Coalesce small inner
    # chunks when this source alone already supplies enough work for the pool.
    if sharding is not None:
        count = sum(map(len, chunks.values()))
        batch_size = max(1, ceildiv_int(count, limit))

    for coord, groups in chunks.items():
        yield jobs(coord, groups)
