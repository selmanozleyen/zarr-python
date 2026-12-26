from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

import numpy as np
import pytest

pytest.importorskip("hypothesis")

import hypothesis.strategies as st
from hypothesis import given

import zarr
from zarr.abc.codec import ReadRequest
from zarr.codecs import BytesCodec, CastValue, GzipCodec, TransposeCodec
from zarr.core.array import _get_chunk_spec
from zarr.core.buffer.core import default_buffer_prototype
from zarr.core.codec_pipeline import codecs_from_list, read_many
from zarr.core.config import config as zarr_config
from zarr.core.indexing import BasicIndexer, OrthogonalIndexer
from zarr.registry import register_read_many
from zarr.storage import MemoryStore

if TYPE_CHECKING:
    from collections.abc import Callable, Generator, Iterator, Sequence
    from typing import Never

    from zarr.abc.codec import Codec
    from zarr.core.indexing import Selector


@pytest.fixture(autouse=True)
def _enable_rectilinear_chunks() -> Generator[None]:
    """Enable rectilinear chunks for all tests in this module."""
    with zarr_config.set({"array.rectilinear_chunks": True}):
        yield


async def test_single_partial_decode_yields_before_io(monkeypatch: pytest.MonkeyPatch) -> None:
    """A single inline read must still allow pending cancellation to run."""
    a = zarr.create_array({}, data=np.arange(4), chunks=(4,), compressors=None)
    arr = a.async_array
    codec = BytesCodec()
    prototype = default_buffer_prototype()
    spec = _get_chunk_spec(arr.metadata, arr._chunk_grid, (0,), arr.config, prototype)
    getter = arr.store_path / arr.metadata.encode_chunk_key((0,))

    async def unexpected_get(*args: Any, **kwargs: Any) -> None:
        pytest.fail("read started after cancellation")

    monkeypatch.setattr(a.store, "get", unexpected_get)
    task = asyncio.create_task(codec.decode_partial([(getter, (slice(1, 3),), spec)]))
    asyncio.get_running_loop().call_soon(task.cancel)
    with pytest.raises(asyncio.CancelledError):
        await task


pipeline_paths = [
    "zarr.core.codec_pipeline.BatchedCodecPipeline",
    "zarr.core.codec_pipeline.FusedCodecPipeline",
]


@pytest.fixture(params=pipeline_paths, ids=["batched", "sync"])
def pipeline_class(request: pytest.FixtureRequest) -> Generator[str]:
    """Temporarily set the codec pipeline class for the test."""
    path = request.param
    with zarr_config.set({"codec_pipeline.path": path}):
        yield path


@pytest.mark.parametrize("stage", ["bytes", "array", "filter", "list_subclass"])
async def test_batched_decode_reused_buffer(stage: str) -> None:
    """A streaming decoder can overwrite its result on the next iteration."""

    class ScratchCodec(BytesCodec):
        async def decode(self, chunks_and_specs: Any) -> Any:
            chunks = await super().decode(chunks_and_specs)

            def reuse() -> Generator[Any, None, None]:
                scratch = default_buffer_prototype().nd_buffer.empty(
                    shape=(2,), dtype=np.dtype("i4"), order="C"
                )
                for chunk in chunks:
                    if chunk is None:
                        yield None
                    else:
                        scratch[:] = chunk
                        yield scratch

            if stage == "list_subclass":

                class StreamingList(list[Any]):
                    def __iter__(self) -> Iterator[Any]:
                        return reuse()

                return StreamingList(chunks)
            return reuse()

    class ScratchGzip(GzipCodec):
        async def decode(self, chunks_and_specs: Any) -> Any:
            chunks = await super().decode(chunks_and_specs)

            def reuse() -> Generator[Any, None, None]:
                scratch = default_buffer_prototype().buffer.from_array_like(np.empty(8, dtype="u1"))
                for chunk in chunks:
                    if chunk is None:
                        yield None
                    else:
                        scratch[:] = chunk.as_array_like()
                        yield scratch

            return reuse()

    with zarr_config.set(
        {"codec_pipeline.path": pipeline_paths[0], "codec_pipeline.batch_size": 3}
    ):
        data = np.array([1, 2, 0, 0, 3, 4], dtype="i4")
        a = zarr.create_array(
            {},
            data=data,
            chunks=(2,),
            serializer=BytesCodec() if stage == "bytes" else ScratchCodec(),
            compressors=[ScratchGzip() if stage == "bytes" else GzipCodec()],
            filters=[TransposeCodec(order=(0,))] if stage == "filter" else [],
        )
        np.testing.assert_array_equal(a[:], data)
        # Separate one-chunk requests can now share a full decode batch.
        keys = [slice(0, 2), slice(4, 6)]
        requests = _requests(a, keys)
        await read_many(a.async_array.codec_pipeline, requests)
        for request, key in zip(requests, keys, strict=True):
            np.testing.assert_array_equal(request.out.as_numpy_array(), data[key])


# ---------------------------------------------------------------------------
# GetResult status tests (low-level pipeline API)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("write_slice", "read_slice", "expected_statuses"),
    [
        (slice(None), slice(None), ("present", "present", "present")),
        (slice(0, 2), slice(None), ("present", "missing", "missing")),
        (None, slice(None), ("missing", "missing", "missing")),
    ],
)
async def test_read_returns_get_results(
    pipeline_class: str,
    write_slice: slice | None,
    read_slice: slice,
    expected_statuses: tuple[str, ...],
) -> None:
    """CodecPipeline.read returns GetResult with correct statuses."""
    store = MemoryStore()
    arr = zarr.open_array(store, mode="w", shape=(6,), chunks=(2,), dtype="int64", fill_value=-1)

    if write_slice is not None:
        arr[write_slice] = 0

    async_arr = arr._async_array
    pipeline = async_arr.codec_pipeline
    metadata = async_arr.metadata

    prototype = default_buffer_prototype()
    config = async_arr.config
    indexer = BasicIndexer(
        read_slice,
        shape=metadata.shape,
        chunk_grid=async_arr._chunk_grid,
    )

    out_buffer = prototype.nd_buffer.empty(
        shape=indexer.shape,
        dtype=metadata.dtype.to_native_dtype(),
        order=config.order,
    )

    results = await pipeline.read(
        [
            (
                async_arr.store_path / metadata.encode_chunk_key(chunk_coords),
                _get_chunk_spec(metadata, async_arr._chunk_grid, chunk_coords, config, prototype),
                chunk_selection,
                out_selection,
                is_complete_chunk,
            )
            for chunk_coords, chunk_selection, out_selection, is_complete_chunk in indexer
        ],
        out_buffer,
        drop_axes=indexer.drop_axes,
    )

    assert len(results) == len(expected_statuses)
    for result, expected_status in zip(results, expected_statuses, strict=True):
        assert result["status"] == expected_status


def _requests(a: Any, keys: Sequence[Selector]) -> list[ReadRequest]:
    arr = a.async_array
    prototype = default_buffer_prototype()

    def request(key: Selector) -> ReadRequest:
        indexer = OrthogonalIndexer(key, arr.shape, arr._chunk_grid)
        out = prototype.nd_buffer.empty(shape=indexer.shape, dtype=arr.dtype, order=arr.order)
        return ReadRequest(
            [
                (
                    arr.store_path / arr.metadata.encode_chunk_key(coords),
                    _get_chunk_spec(arr.metadata, arr._chunk_grid, coords, arr.config, prototype),
                    src,
                    dst,
                    complete,
                )
                for coords, src, dst, complete in indexer
            ],
            out,
        )

    return [request(key) for key in keys]


def test_read_many_protocol_requires_an_implementation() -> None:
    from inspect import isabstract

    from zarr.abc.codec import SupportsReadMany

    class Incomplete(SupportsReadMany):
        pass

    assert isabstract(Incomplete)


async def test_read_many_snapshots_legacy_statuses() -> None:
    from zarr.abc.codec import GetResult

    class Legacy:
        status = GetResult(status="missing")

        async def read(self, *args: Any, **kwargs: Any) -> tuple[GetResult]:
            args[1].as_numpy_array().fill(0)
            self.status["status"] = "present" if args[0][0][0].path.endswith("/1") else "missing"
            return (self.status,)

    a = zarr.create_array({}, shape=(4,), chunks=(2,), dtype="i4")
    result = await read_many(Legacy(), _requests(a, [slice(0, 2), slice(2, 4)]))
    assert result == (({"status": "missing"},), ({"status": "present"},))


def test_registration_does_not_keep_local_classes_alive() -> None:
    import gc
    import weakref

    class Local:
        async def read_many(self, requests: Sequence[ReadRequest]) -> None:
            pass

    ref = weakref.ref(Local)
    register_read_many(Local)
    del Local
    gc.collect()
    assert ref() is None


async def test_read_many_requires_exact_registration() -> None:
    a = zarr.create_array({}, data=np.arange(4), chunks=(2,))
    pipeline = a.async_array.codec_pipeline
    calls: list[str] = []

    class External:
        async def read(self, *args: Any, **kwargs: Any) -> None:
            calls.append("one")
            await pipeline.read(*args, **kwargs)

        async def read_many(self, requests: Sequence[ReadRequest]) -> None:
            calls.append("many")
            for batch, out, axes in requests:
                await pipeline.read(batch, out, drop_axes=axes)

    class Subclass(External):
        pass

    async def check(p: External, expected: list[str]) -> None:
        calls.clear()
        requests = _requests(a, [slice(1, 3), slice(3, 4)])
        assert await read_many(p, requests) is None
        assert calls == expected
        for req, values in zip(requests, [[1, 2], [3]], strict=True):
            np.testing.assert_array_equal(req.out.as_numpy_array(), values)

    await check(External(), ["one", "one"])
    register_read_many(External)
    await check(External(), ["many"])
    with pytest.raises(TypeError, match="define its own read_many"):
        register_read_many(Subclass)
    await check(Subclass(), ["one", "one"])


async def test_read_many_preserves_instance_partial_decoder() -> None:
    from unittest.mock import AsyncMock

    from zarr.core.codec_pipeline import BatchedCodecPipeline

    data = np.arange(4)
    a = zarr.create_array({}, data=data, chunks=(2,), compressors=None)
    codec = BytesCodec()
    custom = AsyncMock(wraps=codec.decode_partial)
    object.__setattr__(codec, "decode_partial", custom)
    with zarr_config.set({"codec_pipeline.batch_size": 2}):
        pipeline = BatchedCodecPipeline.from_codecs([codec])
        requests = _requests(a, [slice(0, 2), slice(2, 4)])
        await read_many(pipeline, requests)
    custom.assert_awaited_once()
    np.testing.assert_array_equal(np.concatenate([r.out.as_numpy_array() for r in requests]), data)


async def test_optional_read_many_propagates_errors() -> None:
    class ExternalPipeline:
        async def read(self, *args: Any, **kwargs: Any) -> Never:
            pytest.fail("must not retry a failed batch")

        async def read_many(self, requests: Sequence[ReadRequest]) -> Never:
            raise AttributeError("failed inside the pipeline")

    a = zarr.create_array({}, data=np.arange(4), chunks=(2,))
    register_read_many(ExternalPipeline)
    with pytest.raises(AttributeError, match="failed inside the pipeline"):
        await read_many(ExternalPipeline(), _requests(a, [slice(0, 1), slice(1, 2)]))


@pytest.mark.parametrize("read_only", [False, True])
async def test_read_many_outputs_and_statuses(pipeline_class: str, read_only: bool) -> None:
    from types import SimpleNamespace

    a = zarr.create_array({}, shape=(6,), chunks=(2,), dtype="i4", fill_value=-1)
    a[:2] = [3, 5]
    requests = _requests(a, [slice(1, 5), slice(0, 2), slice(3, 3)])
    # A third-party pipeline need not inherit from CodecPipeline.
    builtin = a.async_array.codec_pipeline
    pipeline = SimpleNamespace(read=builtin.read) if read_only else builtin
    results = await read_many(pipeline, requests)
    assert results is not None
    assert [[r["status"] for r in group] for group in results] == [
        ["present", "missing", "missing"],
        ["present"],
        [],
    ]
    for req, expected in zip(requests, [[5, -1, -1, -1], [3, 5], []], strict=True):
        np.testing.assert_array_equal(req.out.as_numpy_array(), expected)
    assert await read_many(pipeline, []) == ()


@pytest.mark.parametrize("async_only", [True, False])
@pytest.mark.parametrize(
    ("shards", "starts", "length", "gets"),
    [
        ((128,), [0, 64, 0, 64], 16, 4),  # no reads across untouched inner chunks
        ((128,), [0, 32, 16], 16, 2),  # touching spans
        ((128,), [12, 1, 12], 2, 2),  # one index and one payload in inner chunk 0
        ((128,), [17, 1], 2, 4),  # separate inner chunks
        # Each pair crosses a boundary. Packing across every gap would
        # retain the entire shard, even with one worker.
        ((128,), [15, 31, 47, 63, 79, 95, 111], 2, 14),
        # Once a gap is packed, adjacent extensions must obey the same bound.
        ((128,), [0, 15, 17, 19, 21, 23, 25, 27, 29, 31], 2, 4),
        (None, [12, 1], 2, 2),  # the bytes codec keeps disjoint ranges separate
    ],
)
async def test_read_many_partial_order(
    pipeline_class: str,
    async_only: bool,
    shards: tuple[int, ...] | None,
    starts: list[int],
    length: int,
    gets: int,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import patch

    data = np.arange(128, dtype="i4")
    a = zarr.create_array({}, data=data, chunks=(16,), shards=shards, compressors=None)
    keys = [slice(i, i + length) for i in starts]
    requests = _requests(a, keys)
    store = a.store
    assert isinstance(store, MemoryStore)
    if async_only:
        monkeypatch.setattr(store, "_supports_sync_io", False, raising=False)
    with (
        patch.object(store, "get", wraps=store.get) as get,
        patch.object(store, "get_sync", wraps=store.get_sync) as get_sync,
    ):
        results = await read_many(a.async_array.codec_pipeline, requests)
    assert get.call_count + get_sync.call_count == gets
    assert results is not None
    for req, key, result in zip(requests, keys, results, strict=True):
        assert result == ({"status": "present"},)
        np.testing.assert_array_equal(req.out.as_numpy_array(), data[key])


@pytest.mark.parametrize("async_only", [True, False])
@pytest.mark.parametrize("width", [2, 8])
async def test_read_many_packs_unique_rows(
    pipeline_class: str, async_only: bool, width: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import patch

    from zarr.codecs import ZstdCodec

    data = np.arange(64 * 8, dtype="i4").reshape(64, 8)
    data[16:32, :2] = -1
    a = zarr.create_array(
        {}, data=data, chunks=(16, width), shards=(64, 8), compressors=[ZstdCodec()], fill_value=-1
    )
    if async_only:
        monkeypatch.setattr(a.store, "_supports_sync_io", False, raising=False)
    # Three unique runs, with overlap, duplicates, a boundary and a missing inner chunk.
    keys = [slice(i, j) for i, j in [(30, 32), (0, 3), (14, 18), (1, 4), (30, 32)]]
    requests = _requests(a, keys)
    buffer = default_buffer_prototype().nd_buffer
    with (
        patch.object(buffer, "empty", wraps=buffer.empty) as allocate,
        patch.object(
            ZstdCodec, "_decode_sync", autospec=True, side_effect=ZstdCodec._decode_sync
        ) as decode,
    ):
        results = await read_many(a.async_array.codec_pipeline, requests)
    assert decode.call_count == (7 if width == 2 else 2)
    assert [call.kwargs["shape"] for call in allocate.call_args_list] == [(10, 8)]
    assert results is not None
    for req, key, result in zip(requests, keys, results, strict=True):
        assert result == ({"status": "present"},)
        np.testing.assert_array_equal(req.out.as_numpy_array(), data[key])


async def test_packed_rows_share_one_plan_across_columns(monkeypatch: pytest.MonkeyPatch) -> None:
    from zarr.core.chunk_utils import _ReadTargets
    from zarr.core.codec_pipeline import BatchedCodecPipeline

    data = np.arange(64 * 8).reshape(64, 8)
    a = zarr.create_array({}, data=data, chunks=(64, 1), shards=(64, 8), compressors=None)
    keys = [slice(i, i + 1) for i in range(0, 64, 2)]
    requests = _requests(a, keys)
    execute = BatchedCodecPipeline._execute_read
    plans: list[object] = []

    async def record(self: Any, batch: Any, out: Any, *args: Any) -> Any:
        items = list(batch)
        for _, _, _, target, _ in items:
            if isinstance(target, _ReadTargets) and target.rows is None:
                assert len(target.placements) == 1
                plans.append(target.placements[0][1])
        return await execute(self, items, out, *args)

    monkeypatch.setattr(BatchedCodecPipeline, "_execute_read", record)
    await read_many(a.async_array.codec_pipeline, requests)
    assert len(plans) == 8
    assert all(plan is plans[0] for plan in plans)
    for req, key in zip(requests, keys, strict=True):
        np.testing.assert_array_equal(req.out.as_numpy_array(), data[key])


@pytest.mark.parametrize("shards", [None, (32,)])
async def test_registered_subclass_retains_partial_override(shards: tuple[int, ...] | None) -> None:
    from zarr.core.codec_pipeline import BatchedCodecPipeline
    from zarr.core.metadata.v3 import ArrayV3Metadata

    calls: list[object] = []

    class Custom(BatchedCodecPipeline):
        async def read_many(self, requests: Sequence[ReadRequest]) -> Any:
            return await super().read_many(requests)

        async def decode_partial_batch(self, batch_info: Any) -> Any:
            batch = list(batch_info)
            calls.extend(selection for _, selection, _ in batch)
            return await super().decode_partial_batch(batch)

    register_read_many(Custom)
    a = zarr.create_array({}, data=np.arange(32), chunks=(16,), shards=shards, compressors=None)
    requests = _requests(a, [slice(1, 3), slice(14, 16)])
    assert isinstance(a.metadata, ArrayV3Metadata)
    await read_many(Custom.from_codecs(a.metadata.codecs), requests)
    assert len(calls) == 2
    assert all(isinstance(s, tuple) for s in calls)


async def test_read_many_sharding_subclass_receives_normal_selections() -> None:
    from zarr.codecs import ShardingCodec

    class Custom(ShardingCodec):
        async def _decode_partial_single(
            self, byte_getter: Any, selection: Any, shard_spec: Any
        ) -> Any:
            assert isinstance(selection, tuple)
            return await super()._decode_partial_single(byte_getter, selection, shard_spec)

    with zarr_config.set({"codec_pipeline.path": pipeline_paths[0]}):
        a = zarr.create_array(
            {},
            data=np.arange(32),
            chunks=(32,),
            compressors=None,
            serializer=Custom(chunk_shape=(16,), codecs=[BytesCodec()]),
        )
        requests = _requests(a, [slice(1, 3), slice(14, 16)])
        await read_many(a.async_array.codec_pipeline, requests)
        np.testing.assert_array_equal(requests[0].out.as_numpy_array(), [1, 2])
        np.testing.assert_array_equal(requests[1].out.as_numpy_array(), [14, 15])


async def test_read_many_custom_partial_decoder_skips_gap() -> None:
    from zarr.codecs import ShardingCodec

    sizes = []

    class CopyingBytes(BytesCodec):
        async def _decode_partial_single(
            self, byte_getter: Any, selection: Any, chunk_spec: Any
        ) -> Any:
            result = await super()._decode_partial_single(byte_getter, selection, chunk_spec)
            assert result is not None
            sizes.append(result.shape)
            return result.copy()

    with zarr_config.set({"codec_pipeline.path": pipeline_paths[0]}):
        a = zarr.create_array(
            {},
            data=np.arange(32),
            chunks=(32,),
            compressors=None,
            serializer=ShardingCodec(chunk_shape=(16,), codecs=[CopyingBytes()]),
        )
        requests = _requests(a, [slice(0, 1), slice(15, 16)])
        await read_many(a.async_array.codec_pipeline, requests)
        assert sizes == [(1,), (1,)]
        np.testing.assert_array_equal(requests[0].out.as_numpy_array(), [0])
        np.testing.assert_array_equal(requests[1].out.as_numpy_array(), [15])


async def test_read_many_nested_shard_skips_gap() -> None:
    from unittest.mock import patch

    from zarr.codecs import ShardingCodec, ZstdCodec

    inner = ShardingCodec(chunk_shape=(4,), codecs=[BytesCodec(), ZstdCodec()])
    data = np.arange(256, dtype="i4")
    with zarr_config.set({"codec_pipeline.path": pipeline_paths[0]}):
        a = zarr.create_array(
            {},
            data=data,
            chunks=(256,),
            compressors=None,
            serializer=ShardingCodec(chunk_shape=(128,), codecs=[inner]),
        )
        keys = [slice(0, 1), slice(127, 128)]
        requests = _requests(a, keys)
        with patch.object(
            ZstdCodec, "_decode_sync", autospec=True, side_effect=ZstdCodec._decode_sync
        ) as decode:
            await read_many(a.async_array.codec_pipeline, requests)
        assert decode.call_count == 2
        for req, key in zip(requests, keys, strict=True):
            np.testing.assert_array_equal(req.out.as_numpy_array(), data[key])


@pytest.mark.parametrize("during_io", [False, True])
async def test_read_many_custom_inner_pipeline(
    monkeypatch: pytest.MonkeyPatch, during_io: bool
) -> None:
    from zarr.core.codec_pipeline import BatchedCodecPipeline

    data = np.arange(32, dtype="i4")
    a = zarr.create_array({}, data=data, chunks=(16,), shards=(32,), compressors=None)
    keys = [slice(1, 3), slice(14, 16)]
    requests = _requests(a, keys)
    calls: list[object] = []

    class Custom(BatchedCodecPipeline):
        async def read(self, batch_info: Any, out: Any, drop_axes: tuple[int, ...] = ()) -> Any:
            batch = list(batch_info)
            calls.extend(dst for _, _, _, dst, _ in batch)
            return await super().read(batch, out, drop_axes)

    def switch_pipeline() -> None:
        monkeypatch.setattr("zarr.codecs.sharding.get_pipeline_class", lambda: Custom)

    if during_io:
        get = a.store.get

        async def switch_on_read(*args: Any, **kwargs: Any) -> Any:
            switch_pipeline()
            return await get(*args, **kwargs)

        monkeypatch.setattr(a.store, "get", switch_on_read)
    else:
        switch_pipeline()
    await read_many(a.async_array.codec_pipeline, requests)
    if not during_io:
        assert calls
    assert all(isinstance(dst, tuple) for dst in calls)
    for req, key in zip(requests, keys, strict=True):
        np.testing.assert_array_equal(req.out.as_numpy_array(), data[key])


@pytest.mark.parametrize("compressed", [True, False])
async def test_read_many_bounds_async_groups(
    pipeline_class: str, compressed: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A later store read cannot retain every earlier chunk until final scatter."""
    from zarr.core import codec_pipeline
    from zarr.core.chunk_utils import scatter_chunk as scatter

    data = np.arange(64, dtype="i4")
    a = zarr.create_array(
        {}, data=data, chunks=(4,), compressors=[GzipCodec()] if compressed else None
    )
    store = a.store
    monkeypatch.setattr(store, "_supports_sync_io", False, raising=False)
    read = store.get
    fetched = placed = 0
    # Two fetch slots, plus two decode slots for full Fused reads.
    bound = 4 if compressed and pipeline_class == pipeline_paths[1] else 2

    async def get(*args: Any, **kwargs: Any) -> Any:
        nonlocal fetched
        fetched += 1
        assert fetched - placed <= bound
        return await read(*args, **kwargs)

    def place(*args: Any, **kwargs: Any) -> Any:
        nonlocal placed
        placed += 1
        return scatter(*args, **kwargs)

    monkeypatch.setattr(store, "get", get)
    monkeypatch.setattr(codec_pipeline, "scatter_chunk", place)
    with zarr_config.set(
        {"async.concurrency": 2, "codec_pipeline.max_workers": 2, "codec_pipeline.batch_size": 1}
    ):
        keys = [slice(i, i + 1) for i in range(0, 64, 4)]
        requests = _requests(a, keys)
        await read_many(a.async_array.codec_pipeline, requests)
        assert fetched == placed == len(keys)
        for req, key in zip(requests, keys, strict=True):
            np.testing.assert_array_equal(req.out.as_numpy_array(), data[key])


@pytest.mark.parametrize("compressed", [False, True])
async def test_read_many_async_workers_keep_reading(
    compressed: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A slow first chunk must not hold up the next free worker."""
    with zarr_config.set(
        {
            "codec_pipeline.path": pipeline_paths[1],
            "async.concurrency": 2,
            "codec_pipeline.max_workers": 2,
        }
    ):
        data = np.arange(32, dtype="i4")
        a = zarr.create_array(
            {}, data=data, chunks=(4,), compressors=[GzipCodec()] if compressed else None
        )
        monkeypatch.setattr(a.store, "_supports_sync_io", False, raising=False)
        read = a.store.get
        last = asyncio.Event()
        active = 0

        async def get(key: str, *args: Any, **kwargs: Any) -> Any:
            nonlocal active
            active += 1
            try:
                assert active <= 2
                if key == "c/0":
                    await asyncio.wait_for(last.wait(), 5)
                if key == "c/7":
                    last.set()
                await asyncio.sleep(0)
                return await read(key, *args, **kwargs)
            finally:
                active -= 1

        monkeypatch.setattr(a.store, "get", get)
        keys = [slice(i, i + 1) for i in range(0, 32, 4)]
        requests = _requests(a, keys)
        await read_many(a.async_array.codec_pipeline, requests)
        assert last.is_set()
        for key, req in zip(keys, requests, strict=True):
            np.testing.assert_array_equal(req.out.as_numpy_array(), data[key])


@pytest.mark.parametrize("many", [False, True])
async def test_batched_partial_read_yields_to_cancellation(
    many: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    """An in-memory GET can complete without ever yielding to the event loop."""
    with zarr_config.set(
        {
            "codec_pipeline.path": pipeline_paths[0],
            "async.concurrency": 2,
            "codec_pipeline.batch_size": 1,
        }
    ):
        a = zarr.create_array({}, data=np.arange(32), chunks=(1,), compressors=None)
        original = a.store.get
        calls = 0

        async def get(*args: Any, **kwargs: Any) -> Any:
            nonlocal calls
            calls += 1
            if calls == 1:
                asyncio.get_running_loop().call_soon(task.cancel)
            return await original(*args, **kwargs)

        async def read() -> None:
            if many:
                requests = _requests(a, [slice(0, 16), slice(16, 32)])
                await read_many(a.async_array.codec_pipeline, requests)
            else:
                await a.async_array.getitem(slice(None))

        monkeypatch.setattr(a.store, "get", get)
        task = asyncio.create_task(read())
        with pytest.raises(asyncio.CancelledError):
            await task
        assert 0 < calls <= 2


@pytest.mark.parametrize("partial", [False, True])
async def test_read_many_codec_can_retry_a_failed_batch(partial: bool) -> None:
    from zarr.core.codec_pipeline import BatchedCodecPipeline

    data = np.arange(1, 17)
    a = zarr.create_array(
        {}, data=data, chunks=(1,), compressors=None if partial else [GzipCodec()]
    )
    retries = []

    class RetryingBytes(BytesCodec):
        async def decode_partial(self, batch_info: Any) -> Any:
            batch = list(batch_info)
            try:
                return await super().decode_partial(batch)
            except OSError:
                retries.append("partial")
                return await super().decode_partial(batch)

    class RetryingGzip(GzipCodec):
        async def decode(self, chunks_and_specs: Any) -> Any:
            batch = list(chunks_and_specs)
            try:
                return await super().decode(batch)
            except OSError:
                retries.append("full")
                return await super().decode(batch)

    codec: Any = RetryingBytes() if partial else RetryingGzip()
    method = "_decode_partial_single" if partial else "_decode_single"
    decode = getattr(codec, method)
    first = True

    async def transient(*args: Any, **kwargs: Any) -> Any:
        nonlocal first
        if first:
            first = False
            raise OSError("transient")
        return await decode(*args, **kwargs)

    object.__setattr__(codec, method, transient)
    pipeline = BatchedCodecPipeline.from_codecs(
        [codec] if partial else [BytesCodec(), codec], batch_size=4
    )
    requests = _requests(a, [slice(0, 8), slice(8, 16)])
    with zarr_config.set({"async.concurrency": 2}):
        await asyncio.wait_for(read_many(pipeline, requests), timeout=5)
    assert retries == ["partial" if partial else "full"]
    np.testing.assert_array_equal(np.concatenate([r.out.as_numpy_array() for r in requests]), data)


async def test_nested_partial_read_during_cancel() -> None:
    from zarr.core.codec_pipeline import BatchedCodecPipeline

    started = asyncio.Event()
    finished = []

    class Cleanup(BytesCodec):
        async def decode_partial(self, batch_info: Any) -> Any:
            started.set()
            try:
                await asyncio.Event().wait()
            finally:
                await super().decode_partial(batch_info)
                finished.append(True)

    a = zarr.create_array({}, data=np.arange(4), chunks=(1,), compressors=None)
    pipeline = BatchedCodecPipeline.from_codecs([Cleanup()], batch_size=2)
    task = asyncio.create_task(read_many(pipeline, _requests(a, [slice(0, 2), slice(2, 4)])))
    await asyncio.wait_for(started.wait(), timeout=5)
    task.cancel()
    done, _ = await asyncio.wait([task], timeout=5)
    assert task in done
    assert task.cancelled()
    assert finished


async def test_packing_a_gap_does_not_split_later_overlaps(pipeline_class: str) -> None:
    from unittest.mock import patch

    from zarr.codecs import ZstdCodec

    data = np.arange(2048, dtype="i4")
    a = zarr.create_array({}, data=data, chunks=(16,), shards=(2048,), compressors=[ZstdCodec()])
    keys = [slice(0, 1), slice(15, 1536), slice(16, 1600)]
    requests = _requests(a, keys)
    with patch.object(
        ZstdCodec, "_decode_sync", autospec=True, side_effect=ZstdCodec._decode_sync
    ) as decode:
        await read_many(a.async_array.codec_pipeline, requests)
    # The first chunk can be read twice, but the overlap is decoded only once.
    assert decode.call_count <= 101
    for request, key in zip(requests, keys, strict=True):
        np.testing.assert_array_equal(request.out.as_numpy_array(), data[key])


async def test_read_many_drains_failed_codec_batch() -> None:
    from zarr.core.codec_pipeline import BatchedCodecPipeline

    a = zarr.create_array({}, data=np.arange(1, 5), chunks=(1,), compressors=[GzipCodec()])
    codec = GzipCodec()
    started, drained = asyncio.Event(), asyncio.Event()
    calls = 0

    async def decode(*args: Any, **kwargs: Any) -> None:
        nonlocal calls
        calls += 1
        if calls == 1:
            await started.wait()
            raise OSError("failed decode")
        started.set()
        try:
            await asyncio.Event().wait()
        finally:
            await asyncio.sleep(0)
            drained.set()

    object.__setattr__(codec, "_decode_single", decode)
    pipeline = BatchedCodecPipeline.from_codecs([BytesCodec(), codec], batch_size=4)
    requests = _requests(a, [slice(0, 2), slice(2, 4)])
    with zarr_config.set({"async.concurrency": 2}), pytest.raises(OSError, match="failed decode"):
        await asyncio.wait_for(read_many(pipeline, requests), timeout=5)
    assert calls == 2
    assert drained.is_set()


@pytest.mark.parametrize("limit", [-1, 0])
async def test_fused_async_validates_limit_before_get(
    limit: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    with zarr_config.set({"codec_pipeline.path": pipeline_paths[1]}):
        a = zarr.create_array({}, shape=(4,), chunks=(1,), dtype="i4", compressors=[GzipCodec()])
        monkeypatch.setattr(a.store, "_supports_sync_io", False, raising=False)

        async def unexpected(*args: Any, **kwargs: Any) -> None:
            pytest.fail("GET issued with invalid concurrency")

        monkeypatch.setattr(a.store, "get", unexpected)
        requests = _requests(a, [slice(0, 2), slice(2, 4)])
        with (
            zarr_config.set({"async.concurrency": limit}),
            pytest.raises(ValueError, match="limit"),
        ):
            await read_many(a.async_array.codec_pipeline, requests)


async def test_cancel_packed_read_revokes_inner_targets(monkeypatch: pytest.MonkeyPatch) -> None:
    from zarr.core.chunk_utils import _ReadTargets
    from zarr.core.codec_pipeline import FusedCodecPipeline

    data = np.arange(128 * 4).reshape(128, 4)
    with zarr_config.set({"codec_pipeline.path": pipeline_paths[1]}):
        a = zarr.create_array({}, data=data, chunks=(64, 1), shards=(128, 4))
        monkeypatch.setattr(a.store, "_supports_sync_io", False, raising=False)
        pipeline = a.async_array.codec_pipeline
        assert isinstance(pipeline, FusedCodecPipeline)
        execute = FusedCodecPipeline._execute_read
        inner: list[Any] = []

        async def cancel_inner(self: Any, batch: Any, out: Any, *args: Any, **kwargs: Any) -> Any:
            if self is pipeline:
                return await execute(self, batch, out, *args, **kwargs)
            inner.extend(item[3] for item in batch)
            raise asyncio.CancelledError

        monkeypatch.setattr(FusedCodecPipeline, "_execute_read", cancel_inner)
        with pytest.raises(asyncio.CancelledError):
            await read_many(pipeline, _requests(a, [slice(0, 1), slice(63, 64)]))
        assert len(inner) == 4
        assert all(isinstance(target, _ReadTargets) and not target.placements for target in inner)


async def test_fused_missing_reads_yield_to_cancellation(monkeypatch: pytest.MonkeyPatch) -> None:
    with zarr_config.set(
        {
            "codec_pipeline.path": pipeline_paths[1],
            "async.concurrency": 2,
            "codec_pipeline.max_workers": 2,
        }
    ):
        a = zarr.create_array({}, shape=(48,), chunks=(1,), dtype="i4", compressors=[GzipCodec()])
        monkeypatch.setattr(a.store, "_supports_sync_io", False, raising=False)
        requests = _requests(a, [slice(0, 24), slice(24, 48)])
        for request in requests:
            request.out.as_numpy_array().fill(-1)
        calls = 0

        async def missing(*args: Any, **kwargs: Any) -> None:
            nonlocal calls
            calls += 1
            if calls == 1:
                asyncio.get_running_loop().call_soon(task.cancel)

        monkeypatch.setattr(a.store, "get", missing)
        task = asyncio.create_task(read_many(a.async_array.codec_pipeline, requests))
        with pytest.raises(asyncio.CancelledError):
            await task
        assert 0 < calls <= 4
        for request in requests:
            np.testing.assert_array_equal(request.out.as_numpy_array(), -1)


@pytest.mark.parametrize("compressed", [False, True])
async def test_batched_failure_stops_other_groups_before_cleanup(
    compressed: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    with zarr_config.set(
        {
            "codec_pipeline.path": pipeline_paths[0],
            "async.concurrency": 2,
            "codec_pipeline.batch_size": 2,
        }
    ):
        a = zarr.create_array(
            {},
            shape=(16,),
            chunks=(1,),
            dtype="i4",
            compressors=[GzipCodec()] if compressed else None,
        )
        requests = _requests(a, [slice(0, 8), slice(8, 16)])
        started = asyncio.Event()
        cleanup = asyncio.Event()
        drained = asyncio.Event()
        calls = []

        async def get(key: str, *args: Any, **kwargs: Any) -> None:
            calls.append(key)
            if key == "c/0":
                await started.wait()
                raise OSError("failed group")
            if key == "c/1":
                started.set()
                try:
                    await asyncio.Event().wait()
                finally:
                    cleanup.set()
                    # Give the other group time to finish and claim more work.
                    for _ in range(10):
                        await asyncio.sleep(0)
                    drained.set()
            await cleanup.wait()

        monkeypatch.setattr(a.store, "get", get)
        with pytest.raises(OSError, match="failed group"):
            await asyncio.wait_for(read_many(a.async_array.codec_pipeline, requests), timeout=5)
        assert drained.is_set()
        assert len(calls) <= 4


async def test_shard_packing_respects_instance_decoder(
    pipeline_class: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    from unittest.mock import AsyncMock

    data = np.arange(32)
    a = zarr.create_array({}, data=data, chunks=(16,), shards=(32,), compressors=None)
    monkeypatch.setattr(a.store, "_supports_sync_io", False, raising=False)
    pipeline: Any = a.async_array.codec_pipeline
    codec: Any = pipeline.array_bytes_codec
    wrapped = AsyncMock(wraps=codec.decode_partial)
    object.__setattr__(codec, "decode_partial", wrapped)
    keys = [slice(1, 3), slice(14, 16)]
    requests = _requests(a, keys)
    await read_many(pipeline, requests)
    assert wrapped.await_count == 2
    for request, key in zip(requests, keys, strict=True):
        np.testing.assert_array_equal(request.out.as_numpy_array(), data[key])


@pytest.mark.parametrize("failure", [OSError, asyncio.CancelledError])
@pytest.mark.parametrize("compressed", [False, True])
@pytest.mark.parametrize("batch_size", [1, 4])
async def test_read_many_stops_queued_reads(
    pipeline_class: str,
    monkeypatch: pytest.MonkeyPatch,
    failure: type[BaseException],
    compressed: bool,
    batch_size: int,
) -> None:
    with zarr_config.set(
        {
            "async.concurrency": 1,
            "codec_pipeline.max_workers": 1,
            "codec_pipeline.batch_size": batch_size,
        }
    ):
        a = zarr.create_array(
            {}, data=np.arange(32), chunks=(1,), compressors=[GzipCodec()] if compressed else None
        )
        if compressed:
            monkeypatch.setattr(a.store, "_supports_sync_io", False, raising=False)
        requests = _requests(a, [slice(0, 16), slice(16, 32)])
        calls = []

        def fail(key: str, *args: Any, **kwargs: Any) -> Any:
            calls.append(key)
            raise failure

        async def fail_async(key: str, *args: Any, **kwargs: Any) -> Any:
            return fail(key, *args, **kwargs)

        monkeypatch.setattr(a.store, "get", fail_async)
        monkeypatch.setattr(a.store, "get_sync", fail)
        with pytest.raises(failure):
            await read_many(a.async_array.codec_pipeline, requests)
        await asyncio.sleep(0)
        assert calls == ["c/0"]


@pytest.mark.parametrize("fail_first", [False, True])
async def test_read_many_cancel_during_copy(
    monkeypatch: pytest.MonkeyPatch, fail_first: bool
) -> None:
    import threading

    from zarr.core.chunk_utils import _ReadTargets

    with zarr_config.set(
        {"codec_pipeline.path": pipeline_paths[1], "codec_pipeline.max_workers": 2}
    ):
        a = zarr.create_array({}, data=np.arange(4), chunks=(2,), compressors=None)
        reqs = _requests(a, [slice(2, 4), slice(0, 2)])
        copying = threading.Event()
        draining = asyncio.Event()
        release = threading.Event()
        buffer = type(reqs[1].out)
        original = buffer.__setitem__
        revoke = _ReadTargets.revoke
        assert isinstance(a.store, MemoryStore)
        read = a.store.get_sync
        timed_out = []

        def copy(self: Any, key: Any, value: Any) -> None:
            if self is reqs[1].out:
                copying.set()
                timed_out.append(not release.wait(5))
            original(self, key, value)

        def get(key: str, *args: Any, **kwargs: Any) -> Any:
            if fail_first and key == "c/1":
                assert copying.wait(5)
                raise OSError("second read failed")
            return read(key, *args, **kwargs)

        def drain(target: _ReadTargets) -> asyncio.Future[None] | None:
            waiter = revoke(target)
            if waiter is not None:
                draining.set()
            return waiter

        monkeypatch.setattr(a.store, "get_sync", get)
        monkeypatch.setattr(buffer, "__setitem__", copy)
        monkeypatch.setattr(_ReadTargets, "revoke", drain)
        task = asyncio.create_task(read_many(a.async_array.codec_pipeline, reqs))
        try:
            assert await asyncio.to_thread(copying.wait, 5)
            if not fail_first:
                task.cancel()
            await asyncio.wait_for(draining.wait(), 5)
            task.cancel()
            await asyncio.sleep(0)
            assert not task.done()
            release.set()
            with pytest.raises(asyncio.CancelledError):
                await task
            assert timed_out == [False]
            np.testing.assert_array_equal(reqs[1].out.as_numpy_array(), [0, 1])
        finally:
            release.set()


async def test_read_many_sparse_swapped_rows(monkeypatch: pytest.MonkeyPatch) -> None:
    import sys

    data = np.arange(256, dtype="i4")
    codec = BytesCodec(endian="big" if sys.byteorder == "little" else "little")
    with zarr_config.set({"codec_pipeline.path": pipeline_paths[0]}):
        a = zarr.create_array(
            {}, data=data, chunks=(128,), shards=(256,), serializer=codec, compressors=None
        )
        keys = [slice(0, 1), slice(127, 128)]
        requests = _requests(a, keys)
        conversions = []
        buffer = default_buffer_prototype().nd_buffer
        original = buffer.astype

        def track(self: Any, *args: Any, **kwargs: Any) -> Any:
            conversions.append(self.shape)
            return original(self, *args, **kwargs)

        monkeypatch.setattr(buffer, "astype", track)
        await read_many(a.async_array.codec_pipeline, requests)
        assert (128,) not in conversions
        for req, key in zip(requests, keys, strict=True):
            np.testing.assert_array_equal(req.out.as_numpy_array(), data[key])


async def test_read_many_custom_pipeline_still_merges_touching_rows(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from unittest.mock import patch

    from zarr.core.codec_pipeline import BatchedCodecPipeline

    class Custom(BatchedCodecPipeline):
        pass

    with zarr_config.set({"codec_pipeline.path": pipeline_paths[0]}):
        data = np.arange(64, dtype="i4")
        a = zarr.create_array({}, data=data, chunks=(64,), compressors=None)
        keys = [slice(0, 18), slice(16, 28), slice(28, 38)]
        reqs = _requests(a, keys)
        monkeypatch.setattr("zarr.codecs.sharding.get_pipeline_class", lambda: Custom)
        with patch.object(a.store, "get", wraps=a.store.get) as read:
            await read_many(a.async_array.codec_pipeline, reqs)
        assert read.call_count == 1
        for req, key in zip(reqs, keys, strict=True):
            np.testing.assert_array_equal(req.out.as_numpy_array(), data[key])


async def test_read_many_async_store(pipeline_class: str, monkeypatch: pytest.MonkeyPatch) -> None:
    data = np.arange(12, dtype="i4")
    data[4:8] = 0
    a = zarr.create_array({}, data=data, chunks=(4,), compressors=[GzipCodec()])
    monkeypatch.setattr(a.store, "_supports_sync_io", False, raising=False)
    keys = [slice(3, 10), slice(1, 4), slice(8, 11)]
    requests = _requests(a, keys)
    statuses = await read_many(a.async_array.codec_pipeline, requests)
    assert statuses is not None
    assert [r["status"] for r in statuses[0]] == ["present", "missing", "present"]
    for key, req in zip(keys, requests, strict=True):
        np.testing.assert_array_equal(req.out.as_numpy_array(), data[key])


async def test_read_many_borrowed_results(pipeline_class: str) -> None:
    """A partial decoder may reuse a buffer as its result iterator advances."""
    from zarr.core.codec_pipeline import BatchedCodecPipeline, FusedCodecPipeline

    class ScratchCodec(BytesCodec):
        async def decode_partial(self, batch_info: Any) -> Any:
            chunks = await super().decode_partial(batch_info)

            def reuse() -> Generator[Any, None, None]:
                scratch = default_buffer_prototype().nd_buffer.empty(
                    shape=(2,), dtype=np.dtype("i4"), order="C"
                )
                for chunk in chunks:
                    assert chunk is not None
                    scratch[:] = chunk
                    yield scratch

            return reuse()

    data = np.arange(4, dtype="i4")
    a = zarr.create_array({}, data=data, chunks=(2,), compressors=None)
    requests = _requests(a, [slice(0, 2), slice(2, 4)])
    cls = BatchedCodecPipeline if pipeline_class == pipeline_paths[0] else FusedCodecPipeline
    pipeline = cls.from_codecs([ScratchCodec()], batch_size=2)
    await read_many(pipeline, requests)
    for i, request in enumerate(requests):
        np.testing.assert_array_equal(request.out.as_numpy_array(), data[2 * i : 2 * i + 2])


async def test_read_many_batched_ignores_fused_workers(monkeypatch: pytest.MonkeyPatch) -> None:
    from zarr.core.codec_pipeline import BatchedCodecPipeline

    data = np.arange(16, dtype="i4")
    a = zarr.create_array({}, data=data, chunks=(4,), compressors=None)
    pipeline = BatchedCodecPipeline.from_codecs([BytesCodec()])
    monkeypatch.setattr(
        "zarr.core.codec_pipeline._resolve_max_workers", lambda: pytest.fail("Fused setting")
    )
    with zarr_config.set({"async.concurrency": None}):
        requests = _requests(a, [slice(0, 8), slice(8, 16)])
        await read_many(pipeline, requests)
    np.testing.assert_array_equal(np.concatenate([r.out.as_numpy_array() for r in requests]), data)


async def test_read_many_repeated_indices(pipeline_class: str) -> None:
    data = np.arange(16, dtype="i4")
    a = zarr.create_array({}, data=data, chunks=(4,), shards=(16,), compressors=None)
    repeated = np.tile(np.arange(16), 8)
    requests = _requests(a, [repeated] * 3)
    await read_many(a.async_array.codec_pipeline, requests)
    for request in requests:
        np.testing.assert_array_equal(request.out.as_numpy_array(), data[repeated])


@pytest.mark.parametrize(("cancel", "custom_inner"), [(True, False), (False, False), (True, True)])
async def test_read_many_no_late_writes(
    pipeline_class: str, cancel: bool, custom_inner: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    import threading

    a = zarr.create_array(
        {}, data=np.arange(2), chunks=(1,), shards=(2,) if custom_inner else None, compressors=None
    )
    requests = _requests(a, [slice(0, 1), slice(1, 2)])
    for req in requests:
        req.out.as_numpy_array()[:] = -1
    if custom_inner:
        from zarr.core.codec_pipeline import BatchedCodecPipeline

        class Custom(BatchedCodecPipeline):
            pass

        monkeypatch.setattr("zarr.codecs.sharding.get_pipeline_class", lambda: Custom)
    elif cancel:
        from zarr.storage._common import StorePath

        class CustomPath(StorePath):
            pass

        getter, spec, src, dst, complete = requests[0].batch_info[0]
        assert isinstance(getter, StorePath)
        requests[0] = ReadRequest(
            [(CustomPath(getter.store, getter.path), spec, src, dst, complete)], requests[0].out
        )
    started, release, finished = threading.Event(), threading.Event(), threading.Event()
    store = a.store
    assert isinstance(store, MemoryStore)
    get, get_sync = store.get, store.get_sync

    def blocking(key: str, *args: Any, **kwargs: Any) -> Any:
        # A later failure must surface even while the first GET is blocked.
        if key == "c/1" and not cancel:
            assert started.wait(5)
            raise OSError("read failed")
        started.set()
        assert release.wait(10)
        return get_sync(key, *args, **kwargs)

    async def delayed(key: str, *args: Any, **kwargs: Any) -> Any:
        if key == "c/0" and not cancel:
            assert await asyncio.to_thread(started.wait, 5)
            raise OSError("read failed")
        started.set()
        try:
            assert await asyncio.to_thread(release.wait, 5)
            return await get(key, *args, **kwargs)
        except asyncio.CancelledError:
            finished.set()
            raise

    from zarr.core import chunk_utils, codec_pipeline

    scatter = chunk_utils.scatter_chunk

    def track(*args: Any, **kwargs: Any) -> Any:
        result = scatter(*args, **kwargs)
        finished.set()
        return result

    monkeypatch.setattr(chunk_utils, "scatter_chunk", track)
    monkeypatch.setattr(codec_pipeline, "scatter_chunk", track)
    monkeypatch.setattr(store, "get", delayed)
    monkeypatch.setattr(store, "get_sync", blocking)
    with zarr_config.set({"codec_pipeline.max_workers": 2, "async.concurrency": 2}):
        task = asyncio.create_task(read_many(a.async_array.codec_pipeline, requests))
        try:
            assert await asyncio.to_thread(started.wait, 5)
            if cancel:
                task.cancel()
            with pytest.raises(
                asyncio.CancelledError if cancel else OSError,
                match=None if cancel else "read failed",
            ):
                await asyncio.wait_for(task, 5)
        finally:
            release.set()
        assert await asyncio.to_thread(finished.wait, 5)
    for req in requests:
        np.testing.assert_array_equal(req.out.as_numpy_array(), [-1])


@pytest.mark.parametrize("async_start", [0, 1])
@pytest.mark.parametrize("entry", ["single", "many"])
async def test_fused_read_many_mixed_getters(
    entry: str, async_start: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    """StorePath capabilities depend on the store, even inside one request."""
    with zarr_config.set({"codec_pipeline.path": pipeline_paths[1]}):
        a = zarr.create_array({}, data=np.arange(1, 5), chunks=(1,), compressors=None)
        b = zarr.create_array({}, data=np.arange(11, 15), chunks=(1,), compressors=None)
        monkeypatch.setattr(b.store, "_supports_sync_io", False, raising=False)

        def unexpected(*args: Any, **kwargs: Any) -> Never:
            pytest.fail("getter used the wrong I/O mode")

        monkeypatch.setattr(a.store, "get", unexpected)
        monkeypatch.setattr(b.store, "get_sync", unexpected)
        pipeline = a.async_array.codec_pipeline
        keys = [slice(0, 2), slice(2, 4)] if entry == "many" else [slice(None)]
        requests = _requests(a, keys)
        for i, other in enumerate(_requests(b, keys)):
            batch = list(requests[i].batch_info)
            batch[async_start::2] = other.batch_info[async_start::2]
            requests[i] = requests[i]._replace(batch_info=batch)

        results = await read_many(pipeline, requests)
        assert results == tuple(({"status": "present"},) * len(r.batch_info) for r in requests)
        expected = np.arange(1, 5)
        expected[async_start::2] += 10
        np.testing.assert_array_equal(
            np.concatenate([r.out.as_numpy_array() for r in requests]), expected
        )


async def test_fused_read_many_rechecks_mode_between_groups(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A store can change mode while the preceding group is running."""
    with zarr_config.set({"codec_pipeline.path": pipeline_paths[1], "async.concurrency": 2}):
        a, b, c = [
            zarr.create_array({}, data=np.arange(1, 5), chunks=(1,), compressors=None)
            for _ in range(3)
        ]
        monkeypatch.setattr(b.store, "_supports_sync_io", False, raising=False)
        monkeypatch.setattr(c.store, "_supports_sync_io", False, raising=False)
        assert isinstance(a.store, MemoryStore)
        first, last = a.store.get_sync, c.store.get
        both = asyncio.Barrier(2)

        def switch(*args: Any, **kwargs: Any) -> Any:
            monkeypatch.setattr(b.store, "_supports_sync_io", True)
            return first(*args, **kwargs)

        async def overlap(*args: Any, **kwargs: Any) -> Any:
            await asyncio.wait_for(both.wait(), 5)
            return await last(*args, **kwargs)

        monkeypatch.setattr(a.store, "get_sync", switch)
        monkeypatch.setattr(c.store, "get_sync", lambda *a, **kw: pytest.fail("async-only store"))
        monkeypatch.setattr(c.store, "get", overlap)
        requests = [_requests(v, [slice(i, i + 1)])[0] for i, v in enumerate((a, b, c, c))]
        await read_many(a.async_array.codec_pipeline, requests)
        np.testing.assert_array_equal(
            np.concatenate([r.out.as_numpy_array() for r in requests]), np.arange(1, 5)
        )


async def test_pipeline_private_name_collision(pipeline_class: str) -> None:
    from zarr.core.codec_pipeline import BatchedCodecPipeline, FusedCodecPipeline

    class CustomBatched(BatchedCodecPipeline):
        async def _execute_read(self, *args: Any, **kwargs: Any) -> Never:
            pytest.fail("private subclass helper called")

    class CustomFused(FusedCodecPipeline):
        async def _execute_read(self, *args: Any, **kwargs: Any) -> Never:
            pytest.fail("private subclass helper called")

    a = zarr.create_array({}, data=np.arange(2), chunks=(1,), compressors=None)
    pipeline = CustomBatched if "Batched" in pipeline_class else CustomFused
    custom = pipeline.from_codecs([BytesCodec()])
    requests = _requests(a, [slice(0, 1), slice(1, 2)])
    await read_many(custom, requests)
    for i, req in enumerate(requests):
        np.testing.assert_array_equal(req.out.as_numpy_array(), [i])


async def test_fused_read_many_respects_reduced_pool_limit(monkeypatch: pytest.MonkeyPatch) -> None:
    from zarr.core.codec_pipeline import _get_pool

    with zarr_config.set(
        {
            "codec_pipeline.path": pipeline_paths[1],
            "codec_pipeline.max_workers": 2,
            "async.concurrency": 4,
        }
    ):
        a = zarr.create_array({}, data=np.arange(12), chunks=(1,), compressors=[GzipCodec()])
        monkeypatch.setattr(a.store, "_supports_sync_io", False, raising=False)
        pool = _get_pool(6)
        loop = asyncio.get_running_loop()
        submit = loop.run_in_executor
        pending: set[asyncio.Future[Any]] = set()

        def track(executor: Any, *args: Any) -> Any:
            future = submit(executor, *args)
            if executor is pool:
                pending.add(future)
                future.add_done_callback(pending.discard)
                assert sum(not f.done() for f in pending) <= 2
            return future

        monkeypatch.setattr(loop, "run_in_executor", track)
        await read_many(a.async_array.codec_pipeline, _requests(a, [slice(0, 6), slice(6, 12)]))


@pytest.mark.parametrize("sync_store", [True, False])
async def test_read_many_uses_fused_workers(
    monkeypatch: pytest.MonkeyPatch, sync_store: bool
) -> None:
    import threading

    with zarr_config.set(
        {
            "codec_pipeline.path": pipeline_paths[1],
            "codec_pipeline.max_workers": 2,
            "async.concurrency": 1,
        }
    ):
        size = 1 << 20
        a = zarr.create_array(
            {},
            data=np.ones(2 * size, dtype="u1"),
            chunks=(size,),
            compressors=zarr.codecs.ZstdCodec(),
        )
        requests = _requests(a, [slice(0, 1), slice(size, size + 1)])
        barrier = threading.Barrier(2)
        store = a.store
        assert isinstance(store, MemoryStore)
        monkeypatch.setattr(store, "_supports_sync_io", sync_store, raising=False)
        decode = zarr.codecs.ZstdCodec._decode_sync

        def concurrent(*args: Any, **kwargs: Any) -> Any:
            barrier.wait(timeout=5)
            return decode(*args, **kwargs)

        monkeypatch.setattr(zarr.codecs.ZstdCodec, "_decode_sync", concurrent)
        await read_many(a.async_array.codec_pipeline, requests)


# ---------------------------------------------------------------------------
# write_empty_chunks / read_missing_chunks config tests
# ---------------------------------------------------------------------------


async def test_write_empty_chunks_false_no_store(pipeline_class: str) -> None:
    """With write_empty_chunks=False, fill_value-only chunks should not be stored."""
    store: dict[str, Any] = {}
    arr = zarr.create_array(
        store=store,
        shape=(20,),
        dtype="float64",
        chunks=(10,),
        shards=None,
        compressors=None,
        fill_value=0.0,
        config={"write_empty_chunks": False},
    )
    arr[:] = 0.0  # all fill_value

    # Chunks should NOT be persisted
    assert "c/0" not in store
    assert "c/1" not in store

    # But reading should still return fill values
    np.testing.assert_array_equal(arr[:], np.zeros(20, dtype="float64"))


try:
    import cast_value_rs  # noqa: F401

    _HAS_CAST_VALUE_RS = True
except ModuleNotFoundError:
    _HAS_CAST_VALUE_RS = False

requires_cast_value_rs = pytest.mark.skipif(
    not _HAS_CAST_VALUE_RS, reason="cast-value-rs not installed"
)


@requires_cast_value_rs
@pytest.mark.parametrize(
    ("source_dtype", "target_dtype"),
    [
        # Source is single-byte (no endianness); target is multi-byte (has endianness).
        # Without the fix, BytesCodec.evolve_from_array_spec sees the source dtype,
        # strips its `endian` to None, and then chokes when the chunk_spec dtype
        # gets transformed to the multi-byte target before bytes-decoding.
        ("int8", "int16"),
        ("uint8", "int32"),
        ("int8", "float32"),
        # Source is multi-byte; target is single-byte (the reverse direction also
        # exercises the spec-threading logic).
        ("int16", "int8"),
    ],
)
def test_codec_pipeline_threads_dtype_through_evolve(source_dtype: str, target_dtype: str) -> None:
    """Regression for #3937: each codec must be evolved against the spec it
    will see at runtime, not the original array spec. cast_value transforms
    the dtype between AA codecs and the array->bytes serializer."""
    arr = zarr.create_array(
        store={},
        shape=(4,),
        chunks=(4,),
        dtype=source_dtype,
        fill_value=0,
        filters=[CastValue(data_type=target_dtype)],
        serializer=BytesCodec(endian="little"),
        compressors=[],
        zarr_format=3,
        overwrite=True,
    )
    arr[:] = np.asarray([0, 1, 2, 3], dtype=source_dtype)
    np.testing.assert_array_equal(arr[:], np.asarray([0, 1, 2, 3], dtype=source_dtype))


def test_evolve_threads_spec_preserving_serializer_endian(pipeline_class: str) -> None:
    """Regression for #3937, dependency-free variant.

    `evolve_from_array_spec` must thread the spec FORWARD through the codec chain:
    each codec is evolved against the spec produced by the previous one, not the
    original array spec. An array->array codec that widens the dtype from a
    single-byte type (no endianness) to a multi-byte type means the BytesCodec
    serializer must be evolved against the *widened* dtype — otherwise it sees
    the single-byte source, strips its `endian` to None, and later fails to
    decode the multi-byte data.

    The original regression test for this needs `cast_value_rs` (so it only runs
    in the optional-deps CI job). This variant uses a minimal dtype-widening AA
    codec stub, so it runs everywhere and on both pipelines via `pipeline_class`.
    """
    from dataclasses import dataclass

    from zarr.abc.codec import ArrayArrayCodec
    from zarr.core.array_spec import ArrayConfig, ArraySpec
    from zarr.core.dtype import get_data_type_from_native_dtype
    from zarr.registry import get_pipeline_class

    @dataclass(frozen=True)
    class _WidenToInt16(ArrayArrayCodec):
        """Test-only AA codec: reports the encoded dtype as int16 (no real encode)."""

        is_fixed_size = True

        def to_dict(self) -> dict[str, Any]:
            return {"name": "_widen_to_int16"}

        @classmethod
        def from_dict(cls, data: dict[str, Any]) -> _WidenToInt16:
            return cls()

        def resolve_metadata(self, chunk_spec: ArraySpec) -> ArraySpec:
            from dataclasses import replace

            return replace(chunk_spec, dtype=get_data_type_from_native_dtype(np.dtype("int16")))

        def compute_encoded_size(self, input_byte_length: int, _spec: ArraySpec) -> int:
            return input_byte_length

        async def _decode_single(self, chunk_array: Any, chunk_spec: ArraySpec) -> Any:
            return chunk_array  # pragma: no cover

        async def _encode_single(self, chunk_array: Any, chunk_spec: ArraySpec) -> Any:
            return chunk_array  # pragma: no cover

    zdtype = get_data_type_from_native_dtype(np.dtype("int8"))  # single-byte source
    spec = ArraySpec(
        shape=(4,),
        dtype=zdtype,
        fill_value=zdtype.cast_scalar(0),
        config=ArrayConfig(order="C", write_empty_chunks=False),
        prototype=default_buffer_prototype(),
    )

    from zarr.core.codec_pipeline import BatchedCodecPipeline, FusedCodecPipeline

    pipeline = get_pipeline_class().from_codecs((_WidenToInt16(), BytesCodec(endian="little")))
    evolved = pipeline.evolve_from_array_spec(spec)
    # Both concrete pipelines expose `array_bytes_codec`; narrow off the ABC.
    assert isinstance(evolved, (BatchedCodecPipeline, FusedCodecPipeline))
    serializer = evolved.array_bytes_codec

    # The serializer must keep its little-endian setting: it is evolved against
    # the widened (int16) dtype, not the single-byte source.
    assert isinstance(serializer, BytesCodec)
    assert serializer.endian is not None, (
        "BytesCodec serializer lost its `endian` — evolve_from_array_spec did not "
        "thread the dtype-widening AA codec's spec into the serializer"
    )


# Property-based check of codecs_from_list ordering validation.
#
# Valid codec orderings are exactly: (ArrayArrayCodec)* (ArrayBytesCodec)
# (BytesBytesCodec)*. codecs_from_list walks adjacent pairs and must raise
# TypeError the moment a codec appears in a structurally invalid position --
# notably, a BytesBytesCodec immediately following an ArrayArrayCodec with no
# ArrayBytesCodec in between (which previously built an error message but never
# raised it, falling through to an unrelated ValueError instead).
_AA = "AA"  # ArrayArrayCodec   -> TransposeCodec
_AB = "AB"  # ArrayBytesCodec   -> BytesCodec
_BB = "BB"  # BytesBytesCodec   -> GzipCodec

_CODEC_FACTORY: dict[str, Callable[[], Codec]] = {
    _AA: lambda: TransposeCodec(order=(0, 1)),
    _AB: BytesCodec,
    _BB: GzipCodec,
}


def _expected_codec_order_outcome(labels: list[str]) -> str:
    """Independently predict codecs_from_list's outcome: 'TypeError',
    'ValueError' or 'ok', mirroring its left-to-right scan and the order in
    which it checks ordering violations (TypeError) vs. the ArrayBytes-count
    constraints (ValueError)."""
    prev = None
    seen_array_bytes = False
    for cur in labels:
        if cur == _AA:
            if prev in (_AB, _BB):
                return "TypeError"
        elif cur == _AB:
            if prev == _BB:
                return "TypeError"
            if seen_array_bytes:
                return "ValueError"  # two ArrayBytesCodecs
            seen_array_bytes = True
        else:  # _BB
            if prev == _AA:
                return "TypeError"
        prev = cur
    if not seen_array_bytes:
        return "ValueError"  # Required ArrayBytesCodec was not found
    return "ok"


@given(labels=st.lists(st.sampled_from([_AA, _AB, _BB]), min_size=1, max_size=5))
def test_codecs_from_list_outcome_matches_order_rules(labels: list[str]) -> None:
    codecs = [_CODEC_FACTORY[label]() for label in labels]
    expected = _expected_codec_order_outcome(labels)
    if expected == "TypeError":
        with pytest.raises(TypeError):
            codecs_from_list(codecs)
    elif expected == "ValueError":
        # Raised for a missing array-to-bytes codec and for a second one.
        with pytest.raises(ValueError, match="ArrayBytesCodec"):
            codecs_from_list(codecs)
    else:
        # Valid ordering: must classify without raising.
        aa, _ab, bb = codecs_from_list(codecs)
        assert labels.count(_AA) == len(aa)
        assert labels.count(_BB) == len(bb)


@pytest.mark.filterwarnings("ignore::zarr.errors.ZarrUserWarning")
@pytest.mark.filterwarnings("ignore::zarr.errors.UnstableSpecificationWarning")
@pytest.mark.parametrize("dtype", ["S1", "<U1"])
async def test_numcodecs_filter_decodes_timedelta_into_short_string(
    pipeline_class: str, dtype: str
) -> None:
    """
    Test that a stored chunk is refused if a `numcodecs.astype` filter decodes it to timedelta64
    and the array has a short string data type. NumPy < 2.4.5 writes out of bounds when it
    converts between those.
    """
    from zarr.codecs.numcodecs import AsType

    codecs: dict[str, Any] = {
        "filters": [AsType(encode_dtype="<m8[ns]", decode_dtype="<m8[ns]")],
        # the serializer stores timedelta64, which has a byte order, for both arrays
        "serializer": BytesCodec(endian="little"),
        "compressors": None,
    }
    store = MemoryStore()
    shape: dict[str, Any] = {"shape": (4,), "chunks": (4,)}
    source = zarr.create_array(store, name="source", dtype="<m8[ns]", **shape, **codecs)
    source[:] = np.full(4, 1234567, dtype="<m8[ns]")
    target = zarr.create_array(store, name="target", dtype=dtype, **shape, **codecs)
    # a chunk of the target cannot be written through the array, so copy an encoded one
    chunk = await store.get("source/c/0", prototype=default_buffer_prototype())
    assert chunk is not None
    await store.set("target/c/0", chunk)
    match = "'numcodecs.astype' codec decoded a chunk to data type timedelta64"
    with pytest.raises(ValueError, match=match):
        target[:]
    with pytest.raises(ValueError, match=match):
        target[1:2]
