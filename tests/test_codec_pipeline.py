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
def test_batched_decode_reused_buffer(stage: str) -> None:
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
