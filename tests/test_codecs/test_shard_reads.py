"""Eager read regressions, independent of the optional indexing package."""

from __future__ import annotations

import asyncio
from threading import Barrier, Event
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


@pytest.mark.parametrize("workers", [1, 2])
async def test_cancel_stops_decode_after_current_chunk(
    monkeypatch: pytest.MonkeyPatch, workers: int
) -> None:
    a = zarr.create_array(
        {}, data=np.arange(1, 129), chunks=(1,), shards=(128,), compressors=ZstdCodec()
    )
    started = Barrier(workers + 1, timeout=5)
    finished = Barrier(workers + 1, timeout=5)
    release = Event()
    decode = ZstdCodec._decode_sync
    scatter = ShardingCodec._scatter_inner
    calls: list[None] = []

    def pause(*args: Any, **kwargs: Any) -> Any:
        calls.append(None)
        if not release.is_set():
            started.wait()
            assert release.wait(5)
        return decode(*args, **kwargs)

    def observe(*args: Any, **kwargs: Any) -> None:
        try:
            scatter(*args, **kwargs)
        finally:
            finished.wait()

    monkeypatch.setattr(ZstdCodec, "_decode_sync", pause)
    monkeypatch.setattr(ShardingCodec, "_scatter_inner", observe)
    with zarr.config.set({"async.concurrency": workers}):
        task = asyncio.create_task(a.async_array.getitem(slice(None)))
        try:
            await asyncio.to_thread(started.wait)
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await task
        finally:
            release.set()
        await asyncio.to_thread(finished.wait)
        assert len(calls) == workers


def test_custom_shard_pipeline_roundtrip() -> None:
    class Shift(BatchedCodecPipeline):
        async def write(self, batch_info: Any, value: Any, drop_axes: tuple[int, ...] = ()) -> None:
            shifted = NDBuffer.from_numpy_array(value.as_numpy_array() + 1)
            await super().write(batch_info, shifted, drop_axes=drop_axes)

        async def read(self, batch_info: Any, out: Any, drop_axes: tuple[int, ...] = ()) -> Any:
            result = await super().read(batch_info, out, drop_axes=drop_axes)
            out.as_numpy_array()[:] -= 1
            return result

    class CustomShard(ShardingCodec):
        @property
        def codec_pipeline(self) -> Shift:
            return Shift.from_codecs(self.codecs)

    data = np.arange(1, 9)
    a = zarr.create_array(
        {},
        data=data,
        chunks=(8,),
        compressors=None,
        serializer=CustomShard(chunk_shape=(2,), codecs=[BytesCodec()]),
    )
    assert_array_equal(a[:], data)
    assert_array_equal(a[1:4], data[1:4])


def test_custom_buffer_stays_on_its_owner_thread(monkeypatch: pytest.MonkeyPatch) -> None:
    from threading import get_ident

    class OwnerBuffer(NDBuffer):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, **kwargs)
            self.owner = get_ident()

        def __setitem__(self, key: Any, value: Any) -> None:
            assert self.owner == get_ident()
            super().__setitem__(key, value)

    monkeypatch.setitem(zarr.registry._ndbuffer_registry, "owner", OwnerBuffer)
    with zarr.config.set({"ndbuffer": "owner"}):
        data = np.arange(1, 9)
        a = zarr.create_array({}, data=data, chunks=(2,), shards=(8,), compressors=ZstdCodec())
        assert_array_equal(a[:], data)


@pytest.mark.parametrize("pipeline", ["BatchedCodecPipeline", "FusedCodecPipeline"])
def test_byteswap_only_requested_window(pipeline: str, monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    data = np.arange(1024, dtype="i8")
    codec = BytesCodec(endian="big" if sys.byteorder == "little" else "little")
    sizes = []
    decode = BytesCodec._decode_sync

    def observe(self: BytesCodec, buf: Any, spec: Any) -> Any:
        if spec.dtype.to_native_dtype() == data.dtype:
            sizes.append(len(buf))
        return decode(self, buf, spec)

    with zarr.config.set({"codec_pipeline.path": f"zarr.core.codec_pipeline.{pipeline}"}):
        a = zarr.create_array(
            {}, data=data, chunks=data.shape, shards=data.shape, serializer=codec, compressors=None
        )
        monkeypatch.setattr(BytesCodec, "_decode_sync", observe)
        assert_array_equal(a[42:43], data[42:43])
        assert sizes == [data.itemsize]


@pytest.mark.parametrize("values", [(1, 2, 0, 0), (1, 0, 2, 0)])
async def test_sparse_shard_shares_present_chunks(
    monkeypatch: pytest.MonkeyPatch, values: tuple[int, ...]
) -> None:
    data = np.array(values)
    a = zarr.create_array(
        {}, data=data, chunks=(1,), shards=(4,), compressors=ZstdCodec(), fill_value=0
    )
    both = Barrier(2, timeout=5)
    decode = ZstdCodec._decode_sync

    def observe(*args: Any, **kwargs: Any) -> Any:
        both.wait()
        return decode(*args, **kwargs)

    monkeypatch.setattr(ZstdCodec, "_decode_sync", observe)
    with zarr.config.set({"async.concurrency": 2}):
        assert_array_equal(await a.async_array.getitem(slice(None)), data)


async def test_large_raw_shard_yields_between_batches(monkeypatch: pytest.MonkeyPatch) -> None:
    data = np.arange(1, 513, dtype="i4")
    a = zarr.create_array({}, data=data, chunks=(1,), shards=data.shape, compressors=None)
    loop = asyncio.get_running_loop()
    seen = []
    count = 0
    decode = BytesCodec._decode_sync

    def observe(self: BytesCodec, chunk: Any, spec: Any) -> Any:
        nonlocal count
        if len(chunk) == data.itemsize:
            count += 1
            if count == 1:
                loop.call_soon(lambda: seen.append(count))
        return decode(self, chunk, spec)

    monkeypatch.setattr(BytesCodec, "_decode_sync", observe)
    assert_array_equal(await a.async_array.getitem(slice(None)), data)
    assert seen
    assert seen[0] < data.size
