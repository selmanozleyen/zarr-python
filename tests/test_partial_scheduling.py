"""The default partial decoder owns its worker lifetime."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

import zarr
from zarr.codecs import BytesCodec
from zarr.core.array import _get_chunk_spec
from zarr.core.buffer.core import default_buffer_prototype

if TYPE_CHECKING:
    from zarr.abc.store import ByteGetter
    from zarr.core.array_spec import ArraySpec
    from zarr.core.indexing import SelectorTuple


@pytest.mark.parametrize("error", [OSError, asyncio.CancelledError])
async def test_partial_decode_stops_and_drains_peers(error: type[BaseException]) -> None:
    started = asyncio.Event()
    drained = asyncio.Event()
    seen = []

    class Delegating(BytesCodec):
        async def decode_partial(self, batch_info: Any) -> Any:
            return await super().decode_partial(batch_info)

        async def _decode_partial_single(
            self, byte_getter: ByteGetter, selection: SelectorTuple, chunk_spec: ArraySpec
        ) -> None:
            seen.append(selection)
            if len(seen) == 1:
                await started.wait()
                raise error
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                await asyncio.sleep(0)
                drained.set()

    a = zarr.create_array({}, data=np.arange(4), chunks=(4,), compressors=None).async_array
    spec = _get_chunk_spec(a.metadata, a._chunk_grid, (0,), a.config, default_buffer_prototype())
    batch = [(a.store_path / "c/0", (slice(i, i + 1),), spec) for i in range(4)]
    with zarr.config.set({"async.concurrency": 2}), pytest.raises(error):
        await asyncio.wait_for(Delegating().decode_partial(batch), timeout=5)

    assert drained.is_set()
    assert len(seen) == 2


@pytest.mark.parametrize("limit", [-1, 0])
@pytest.mark.parametrize("count", [1, 2])
async def test_invalid_limit_does_not_turn_partial_reads_into_missing(
    limit: int, count: int
) -> None:
    a = zarr.create_array({}, data=np.arange(4), chunks=(2,), compressors=None).async_array
    spec = _get_chunk_spec(a.metadata, a._chunk_grid, (0,), a.config, default_buffer_prototype())
    batch = [(a.store_path / f"c/{i}", (slice(None),), spec) for i in range(2)]
    with zarr.config.set({"async.concurrency": limit}), pytest.raises(ValueError, match="limit"):
        await BytesCodec().decode_partial(batch[:count])


async def test_self_cancel_before_return_stops_peers() -> None:
    from zarr.core.common import _map_reads

    started = asyncio.Event()
    calls = []

    async def read(i: int) -> None:
        calls.append(i)
        if i == 0:
            await started.wait()
            task = asyncio.current_task()
            assert task is not None
            task.cancel()
        else:
            started.set()
            await asyncio.Event().wait()

    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(_map_reads(range(6), read, 2), timeout=5)
    assert calls == [0, 1]


async def test_cancellation_during_failure_cleanup() -> None:
    from zarr.core.common import _map_reads

    started, cleaning, release, drained = (asyncio.Event() for _ in range(4))

    async def read(i: int) -> None:
        if i == 0:
            await started.wait()
            raise OSError("read failed")
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaning.set()
            await release.wait()
            drained.set()

    task = asyncio.create_task(_map_reads(range(4), read, 2))
    await asyncio.wait_for(cleaning.wait(), timeout=5)
    task.cancel()
    await asyncio.sleep(0)
    task.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=5)
    assert drained.is_set()


async def test_repeated_cancellation_does_not_interrupt_getter_cleanup() -> None:
    from zarr.core.common import _map_reads

    started, cleaning, release, drained = (asyncio.Event() for _ in range(4))

    async def read(i: int) -> None:
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            cleaning.set()
            await release.wait()
            drained.set()

    task = asyncio.create_task(_map_reads(range(4), read, 1))
    await asyncio.wait_for(started.wait(), timeout=5)
    task.cancel()
    await asyncio.wait_for(cleaning.wait(), timeout=5)
    task.cancel()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await asyncio.wait_for(task, timeout=5)
    assert drained.is_set()


async def test_read_during_cancellation_cleanup() -> None:
    from zarr.core.common import _check_read_cancelled, _map_reads

    async def read(i: int) -> int:
        await asyncio.sleep(0)
        _check_read_cancelled()
        return i

    task = asyncio.current_task()
    assert task is not None
    task.cancel()
    try:
        with pytest.raises(asyncio.CancelledError):
            await asyncio.sleep(0)
        assert await _map_reads(range(2), read, 1) == (0, 1)
    finally:
        task.uncancel()


async def test_recovered_task_group_failure_is_not_cancellation() -> None:
    from zarr.core.common import _map_reads

    async def fail() -> None:
        raise OSError("transient")

    async def read(i: int) -> int:
        try:
            async with asyncio.TaskGroup() as group:
                group.create_task(fail())
        except* OSError:
            pass
        return i

    assert await _map_reads(range(4), read, 2) == (0, 1, 2, 3)


@pytest.mark.parametrize("batch_size", [1, 4])
async def test_partial_limit_is_scoped_to_one_read(batch_size: int) -> None:
    from unittest.mock import patch

    data = np.arange(32)
    with zarr.config.set(
        {
            "codec_pipeline.path": "zarr.core.codec_pipeline.BatchedCodecPipeline",
            "codec_pipeline.batch_size": batch_size,
        }
    ):
        a = zarr.create_array({}, data=data, chunks=(2,), compressors=None).async_array
    for limit in (None, 2):
        with (
            zarr.config.set({"async.concurrency": limit}),
            patch.object(zarr.config, "get", wraps=zarr.config.get) as get,
        ):
            result = await a.getitem(slice(None))
            assert sum(call.args == ("async.concurrency",) for call in get.call_args_list) == 1
        np.testing.assert_array_equal(result, data)
    with zarr.config.set({"async.concurrency": 0}), pytest.raises(ValueError, match="limit"):
        await a.getitem(slice(None))
