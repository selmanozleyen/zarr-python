"""Exercise the private scheduler before wiring it to the array accessors."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import zarr
from zarr.core.sync import sync
from zarr.experimental._gather import _execute

if TYPE_CHECKING:
    from collections.abc import Callable

    from zarr_indexing import LazyArray

    from zarr.types import AnyArray

indexing = pytest.importorskip("zarr_indexing")
if not hasattr(indexing.LazyArray, "with_plan_executor"):
    pytest.skip("requires zarr-indexing with plan executors", allow_module_level=True)


def _view(a: AnyArray) -> LazyArray:
    from zarr_indexing import LazyArray

    return LazyArray.from_zarr(a, grids=a._chunk_grid.dimensions)


async def _read(view: LazyArray) -> np.ndarray[Any, Any]:
    source = view.array
    assert isinstance(source, zarr.Array)
    out = np.empty(view.shape, dtype=source.dtype)
    await _execute(source.async_array, view, out)
    return out


@pytest.mark.parametrize("pipeline", ["BatchedCodecPipeline", "FusedCodecPipeline"])
def test_sharded_custom_serializer_crops_after_decode(pipeline: str) -> None:
    from zarr.codecs import BytesCodec
    from zarr.core.buffer.cpu import NDBuffer

    class Reverse(BytesCodec):
        def _encode_sync(self, x: Any, spec: Any) -> Any:
            return super()._encode_sync(NDBuffer.from_numpy_array(x.as_numpy_array()[::-1]), spec)

        def _decode_sync(self, x: Any, spec: Any) -> Any:
            decoded = super()._decode_sync(x, spec)
            return NDBuffer.from_numpy_array(decoded.as_numpy_array()[::-1])

        async def _decode_partial_single(self, getter: Any, selection: Any, spec: Any) -> Any:
            buf = await getter.get(spec.prototype)
            return None if buf is None else self._decode_sync(buf, spec)[selection]

    with zarr.config.set({"codec_pipeline.path": f"zarr.core.codec_pipeline.{pipeline}"}):
        a = zarr.create_array(
            {}, data=np.arange(8), chunks=(4,), shards=(8,), serializer=Reverse(), compressors=None
        )
        assert_array_equal(a[:2], [0, 1])
        assert_array_equal(sync(_read(_view(a)[:2])), [0, 1])


async def test_custom_shard_decodes_share_worker_budget() -> None:
    from zarr.codecs import GzipCodec

    active = peak = 0

    class CustomGzip(GzipCodec):
        async def _decode_single(self, *args: Any, **kwargs: Any) -> Any:
            nonlocal active, peak
            active += 1
            peak = max(active, peak)
            try:
                await asyncio.sleep(0)
                return await super()._decode_single(*args, **kwargs)
            finally:
                active -= 1

    data = np.arange(16)
    with zarr.config.set({"async.concurrency": 2, "codec_pipeline.batch_size": 4}):
        a = zarr.create_array({}, data=data, chunks=(1,), shards=(16,), compressors=CustomGzip())
        assert_array_equal(await _read(_view(a)), data)
    assert peak == 2


def test_changed_fused_pipeline_keeps_sync_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    from zarr.codecs import ZstdCodec

    with zarr.config.set({"codec_pipeline.path": "zarr.core.codec_pipeline.FusedCodecPipeline"}):
        a = zarr.create_array(
            {}, data=np.arange(8), chunks=(2,), shards=(8,), compressors=ZstdCodec()
        )

    async def unexpected(*args: Any) -> Any:
        raise AssertionError("Fused reads should still use the synchronous codec")

    monkeypatch.setattr(ZstdCodec, "decode", unexpected)
    assert_array_equal(a[:], np.arange(8))
    assert_array_equal(sync(_read(_view(a)[:])), np.arange(8))


@pytest.mark.parametrize(("width", "bound"), [(1, 9), (131072, 8)])
async def test_lazy_limits_decoded_buffers_per_job(
    monkeypatch: pytest.MonkeyPatch, width: int, bound: int
) -> None:
    from zarr.codecs import ZstdCodec

    data = np.broadcast_to(np.arange(1, 34, dtype="i8")[:, None], (33, width)).copy()
    a = zarr.create_array(
        {}, data=data, chunks=(1, width), shards=data.shape, compressors=ZstdCodec()
    )
    decode = ZstdCodec._decode_sync
    calls = 0

    def count(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        return decode(*args, **kwargs)

    # Run each job before the next one starts, as when other workers are busy.
    async def inline(fn: Callable[..., Any], *args: Any, **kwargs: Any) -> Any:
        before = calls
        result = fn(*args, **kwargs)
        assert calls - before <= bound
        return result

    monkeypatch.setattr(ZstdCodec, "_decode_sync", count)
    monkeypatch.setattr(asyncio, "to_thread", inline)
    with zarr.config.set({"async.concurrency": 4}):
        assert_array_equal(await _read(_view(a)[:, 0]), data[:, 0])
    assert calls == len(data)


@pytest.mark.parametrize("workers", [1, 2])
def test_cancel_stops_lazy_shard_batch(monkeypatch: pytest.MonkeyPatch, workers: int) -> None:
    from threading import Barrier, Event

    from zarr.codecs import ZstdCodec

    # Fixed strides would send all present chunks to just one of two workers.
    data = np.arange(32)
    data[::2] = 0
    a = zarr.create_array(
        {}, data=data, chunks=(1,), shards=(32,), compressors=ZstdCodec(), fill_value=0
    )
    decode = ZstdCodec._decode_sync
    release = Event()
    started = Barrier(workers + 1, timeout=5)
    calls: list[None] = []

    async def cancel() -> None:
        def pause(*args: Any, **kwargs: Any) -> Any:
            calls.append(None)
            if not release.is_set():
                started.wait()
                assert release.wait(5)
            return decode(*args, **kwargs)

        monkeypatch.setattr(ZstdCodec, "_decode_sync", pause)
        task = asyncio.create_task(_read(_view(a)))
        try:
            await asyncio.to_thread(started.wait)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            release.set()

    with zarr.config.set({"async.concurrency": workers}):
        asyncio.run(cancel())  # Wait for the loop's worker threads to exit.
    assert len(calls) == workers


def test_lazy_byteswap_window(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    from zarr.codecs import BytesCodec

    data = np.arange(1024, dtype="i8")
    a = zarr.create_array(
        {},
        data=data,
        chunks=data.shape,
        shards=data.shape,
        serializer=BytesCodec(endian="big" if sys.byteorder == "little" else "little"),
        compressors=None,
    )
    sizes = []
    decode = BytesCodec._decode_sync

    def observe(self: BytesCodec, buf: Any, spec: Any) -> Any:
        if spec.dtype.to_native_dtype() == data.dtype:
            sizes.append(len(buf))
        return decode(self, buf, spec)

    monkeypatch.setattr(BytesCodec, "_decode_sync", observe)
    assert_array_equal(sync(_read(_view(a)[42:43])), data[42:43])
    assert sizes == [data.itemsize]


@pytest.mark.parametrize("shape", [(256,), (16, 16)])
async def test_stream_independent_shards(
    shape: tuple[int, ...], monkeypatch: pytest.MonkeyPatch
) -> None:
    from zarr_indexing import iteration

    data = np.arange(256).reshape(shape)
    a = zarr.create_array({}, data=data, chunks=(1,) * data.ndim, shards=(4,) * data.ndim)
    project = iteration.iter_chunk_reads
    get = a.store.get
    planned = 0

    def observe(*args: Any) -> Any:
        nonlocal planned
        for piece in project(*args):
            planned += 1
            yield piece

    async def read(*args: Any, **kwargs: Any) -> Any:
        assert planned < data.size
        monkeypatch.setattr(a.store, "get", get)
        return await get(*args, **kwargs)

    monkeypatch.setattr(iteration, "iter_chunk_reads", observe)
    monkeypatch.setattr(a.store, "get", read)
    with zarr.config.set({"async.concurrency": 2}):
        assert_array_equal(await _read(_view(a)), data)


async def test_start_independent_shards_before_sharing_workers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from zarr.codecs import ZstdCodec

    data = np.arange(1, 13)
    a = zarr.create_array({}, data=data, chunks=(1,), shards=(4,), compressors=ZstdCodec())
    waiting: set[str] = set()
    started = asyncio.Event()
    get = a.store.get

    async def hold(key: str, *args: Any, **kwargs: Any) -> Any:
        waiting.add(key)
        if len(waiting) == 3:
            started.set()
        await asyncio.wait_for(started.wait(), 3)
        return await get(key, *args, **kwargs)

    monkeypatch.setattr(a.store, "get", hold)
    with zarr.config.set({"async.concurrency": 4}):
        assert_array_equal(await _read(_view(a)), data)


async def test_custom_buffer_stays_on_its_owner_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    from threading import get_ident

    from zarr.codecs import ZstdCodec
    from zarr.core.buffer.cpu import NDBuffer

    class Owner(NDBuffer):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.owner = get_ident()

        def as_numpy_array(self) -> Any:
            assert self.owner == get_ident()
            return super().as_numpy_array()

    monkeypatch.setitem(zarr.registry._ndbuffer_registry, "owner", Owner)
    with zarr.config.set({"ndbuffer": "owner", "async.concurrency": 2}):
        data = np.arange(16)
        a = zarr.create_array({}, data=data, chunks=(1,), shards=(8,), compressors=ZstdCodec())
        assert_array_equal(sync(_read(_view(a)[:])), data)
        assert_array_equal(await _read(_view(a)[:]), data)


@pytest.mark.parametrize("dense", [0, 3])
@pytest.mark.parametrize("sparse", [False, True])
async def test_sparse_shards_release_decode_workers(
    monkeypatch: pytest.MonkeyPatch, dense: int, sparse: bool
) -> None:
    from threading import Barrier, local

    from zarr.codecs import ZstdCodec

    data = np.zeros((4, 64), dtype="i1")
    if sparse:
        data[:, 0] = -1
    data[dense] = np.arange(1, 65)
    a = zarr.create_array({}, data=data, chunks=(1, 1), shards=(1, 64), compressors=ZstdCodec())
    decode = ZstdCodec._decode_sync
    started = Barrier(4, timeout=5)
    thread = local()

    def hold(self: ZstdCodec, *args: Any, **kwargs: Any) -> Any:
        block = decode(self, *args, **kwargs)
        if block.as_numpy_array().item() > 0 and not hasattr(thread, "seen"):
            thread.seen = True
            started.wait()
        return block

    monkeypatch.setattr(ZstdCodec, "_decode_sync", hold)
    with zarr.config.set({"async.concurrency": 4}):
        assert_array_equal(await _read(_view(a)[:]), data)


@pytest.mark.parametrize("pipeline", ["BatchedCodecPipeline", "FusedCodecPipeline"])
async def test_shard_skips_corrupt_gap(pipeline: str) -> None:
    from zarr.codecs import Crc32cCodec

    store: dict[str, Any] = {}
    with zarr.config.set({"codec_pipeline.path": f"zarr.core.codec_pipeline.{pipeline}"}):
        data = np.arange(1, 17, dtype="u1")
        a = zarr.create_array(
            store, data=data, chunks=(1,), shards=(16,), compressors=Crc32cCodec()
        )
        # Each chunk has one payload byte and four checksum bytes.
        store["c/0"].as_numpy_array()[5] ^= 255
        runs = np.array([3, 0, 3])
        assert_array_equal(await _read(_view(a).oindex[runs]), [4, 1, 4])
        with pytest.raises(ValueError, match="checksum"):
            await _read(_view(a)[1:2])
