"""Execute a lazy Zarr selection on the current event loop."""

from __future__ import annotations

from functools import partial
from itertools import chain, islice
from typing import TYPE_CHECKING, Any

from zarr.codecs.sharding import _in_chunk_worker
from zarr.core._gather import _chunk_jobs, _interleave
from zarr.core.codec_pipeline import FusedCodecPipeline, _resolve_max_workers
from zarr.core.common import concurrent_foreach
from zarr.core.config import config as zarr_config

if TYPE_CHECKING:
    from collections.abc import Iterable, Iterator

    import numpy.typing as npt
    from zarr_indexing import ChunkPlan, LazyArray

    from zarr.core._gather import _Job
    from zarr.core.array import AsyncArray


async def _execute(
    source: AsyncArray[Any], request: LazyArray | ChunkPlan, out: npt.NDArray[Any]
) -> None:
    if not out.size:
        return
    limit = zarr_config.get("async.concurrency") or 1000
    if type(source.codec_pipeline) is FusedCodecPipeline:
        limit = min(limit, _resolve_max_workers())
    pending = _schedule(_chunk_jobs(source.codec_pipeline, source, [(request, out)], limit))
    # Avoid creating hundreds of idle tasks for a one-chunk selection.
    initial = list(islice(pending, limit))
    if initial:
        workers = len(initial)
        jobs = chain(initial, pending)
        del initial  # Release the first shard readers as soon as the pool consumes them.
        token = _in_chunk_worker.set(True)
        try:
            await concurrent_foreach(((job,) for job in jobs), _run, workers)
        finally:
            _in_chunk_worker.reset(token)


def _schedule(groups: Iterable[_Job | Iterator[_Job]]) -> Iterator[_Job]:
    """Start independent fetches first, then help finish the remaining shards."""
    active: dict[Iterator[_Job], None] = {}

    async def drain(first: _Job, group: Iterator[_Job]) -> None:
        await first()
        for job in group:
            await job()
        del active[group]

    for group in groups:
        if callable(group):
            yield group
            continue
        active[group] = None
        yield partial(drain, next(group), group)
    # _interleave snapshots the active groups. All workers advance these
    # iterators synchronously on the same loop, so each job runs once.
    yield from _interleave(active)


async def _run(job: _Job) -> None:
    await job()
