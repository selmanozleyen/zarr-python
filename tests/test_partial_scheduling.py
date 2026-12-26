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
