"""Execute a lazy Zarr selection on the current event loop."""

from __future__ import annotations

from itertools import chain, islice
from threading import Event
from typing import TYPE_CHECKING, Any

from zarr.codecs.sharding import _chunk_stop
from zarr.core._gather import _chunk_jobs, _schedule
from zarr.core.codec_pipeline import FusedCodecPipeline, _resolve_max_workers
from zarr.core.common import concurrent_foreach
from zarr.core.config import config as zarr_config

if TYPE_CHECKING:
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
    pending = _schedule(_chunk_jobs(source.codec_pipeline, source, request, out, limit), limit)
    # Avoid creating hundreds of idle tasks for a one-chunk selection.
    initial = list(islice(pending, limit))
    if initial:
        workers = len(initial)
        jobs = chain(iter(initial), pending)
        del initial  # Release the first shard readers as soon as the pool consumes them.
        stop = Event()
        token = _chunk_stop.set(stop)
        try:
            await concurrent_foreach(((job,) for job in jobs), _run, workers)
        finally:
            stop.set()
            _chunk_stop.reset(token)


async def _run(job: _Job) -> None:
    await job()
