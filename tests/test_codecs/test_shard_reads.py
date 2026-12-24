"""Eager read regressions, independent of the optional indexing package."""

from __future__ import annotations

import asyncio
from threading import Event
from typing import Any

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import zarr
from zarr.codecs import BytesCodec, Crc32cCodec, ShardingCodec, ZstdCodec
from zarr.core.buffer.cpu import NDBuffer
from zarr.core.codec_pipeline import BatchedCodecPipeline

FUSED = "zarr.core.codec_pipeline.FusedCodecPipeline"


def test_nested_bytes_subclass_full_and_partial() -> None:
    class Shift(BytesCodec):
        def _encode_sync(self, chunk_array: Any, chunk_spec: Any) -> Any:
            shifted = NDBuffer.from_numpy_array(chunk_array.as_numpy_array() + 1)
            return super()._encode_sync(shifted, chunk_spec)

        def _decode_sync(self, chunk_bytes: Any, chunk_spec: Any) -> Any:
            decoded = super()._decode_sync(chunk_bytes, chunk_spec)
            return NDBuffer.from_numpy_array(decoded.as_numpy_array() - 1)

    data = np.arange(1, 9)
    with zarr.config.set({"codec_pipeline.path": FUSED}):
        a = zarr.create_array(
            {},
            data=data,
            chunks=(4,),
            shards=(8,),
            serializer=ShardingCodec(chunk_shape=(2,), codecs=[Shift()]),
            compressors=None,
        )
        assert_array_equal(a[:], data)
        assert_array_equal(a[:3], data[:3])


def test_nested_custom_buffer(monkeypatch: pytest.MonkeyPatch) -> None:
    class CustomBuffer(NDBuffer):
        pass

    monkeypatch.setitem(zarr.registry._ndbuffer_registry, "custom", CustomBuffer)
    with zarr.config.set({"codec_pipeline.path": FUSED, "ndbuffer": "custom"}):
        data = np.arange(1, 9)
        a = zarr.create_array(
            {},
            data=data,
            chunks=(4,),
            shards=(8,),
            serializer=ShardingCodec(chunk_shape=(2,), codecs=[BytesCodec()]),
            compressors=None,
        )
        assert_array_equal(a[:2], data[:2])


def test_custom_partial_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    class Partial(BatchedCodecPipeline):
        @property
        def supports_partial_decode(self) -> bool:
            return True

        async def decode_partial_batch(self, batch_info: Any) -> Any:
            return [NDBuffer.from_numpy_array(np.array([77, 88])) for _ in batch_info]

    a = zarr.create_array({}, zarr_format=2, data=np.arange(8), chunks=(8,))
    base = a.async_array.codec_pipeline
    assert isinstance(base, BatchedCodecPipeline)
    pipeline = Partial.from_codecs(base)
    monkeypatch.setattr(
        type(a.async_array), "codec_pipeline", property(lambda self: pipeline), raising=False
    )
    assert_array_equal(a[:2], [77, 88])


@pytest.mark.parametrize("pipeline", ["BatchedCodecPipeline", "FusedCodecPipeline"])
def test_nested_skip_corrupt_gap(pipeline: str) -> None:
    leaf = ShardingCodec(chunk_shape=(1,), codecs=[BytesCodec(), Crc32cCodec()])
    middle = ShardingCodec(chunk_shape=(4,), codecs=[leaf], index_location="start")
    store: dict[str, Any] = {}
    with zarr.config.set({"codec_pipeline.path": f"zarr.core.codec_pipeline.{pipeline}"}):
        a = zarr.create_array(
            store,
            data=np.arange(1, 17, dtype="u1"),
            chunks=(8,),
            shards=(16,),
            serializer=middle,
            compressors=None,
        )
        # Corrupt leaf 1 between the two requested leaves.
        store["c/0"].as_numpy_array()[middle._shard_index_size((2,)) + 5] ^= 255
        assert_array_equal(a.oindex[np.array([3, 0, 3])], [4, 1, 4])
        with pytest.raises(ValueError, match="checksum"):
            a[1:2]


async def test_cancel_stops_decode_after_current_chunk(monkeypatch: pytest.MonkeyPatch) -> None:
    a = zarr.create_array(
        {}, data=np.arange(1, 129), chunks=(1,), shards=(128,), compressors=ZstdCodec()
    )
    started, release, finished = Event(), Event(), Event()
    decode = ZstdCodec._decode_sync
    scatter = ShardingCodec._scatter_inner
    calls = 0

    def pause(*args: Any, **kwargs: Any) -> Any:
        nonlocal calls
        calls += 1
        started.set()
        assert release.wait(5)
        return decode(*args, **kwargs)

    def observe(*args: Any, **kwargs: Any) -> None:
        try:
            scatter(*args, **kwargs)
        finally:
            finished.set()

    monkeypatch.setattr(ZstdCodec, "_decode_sync", pause)
    monkeypatch.setattr(ShardingCodec, "_scatter_inner", observe)
    with zarr.config.set({"async.concurrency": 1}):
        task = asyncio.create_task(a.async_array.getitem(slice(None)))
        try:
            assert await asyncio.to_thread(started.wait, 5)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            release.set()
        assert await asyncio.to_thread(finished.wait, 5)
        assert calls == 1
