"""These tests also run in a plain Zarr install without zarr-indexing."""

import sys
from types import ModuleType

import numpy as np
import pytest
from numpy.testing import assert_array_equal

import zarr


@pytest.mark.parametrize("installed", [False, True])
async def test_optional_indexing(monkeypatch: pytest.MonkeyPatch, installed: bool) -> None:
    module = ModuleType("zarr_indexing") if installed else None
    monkeypatch.setitem(sys.modules, "zarr_indexing", module)
    data = np.arange(16)
    arr = zarr.create_array({}, data=data, chunks=(2,), shards=(8,))
    message = "Upgrade zarr-indexing" if installed else "Install zarr-indexing"
    for source in (arr, arr.async_array):
        assert not hasattr(source, "lazy")
        with pytest.raises(AttributeError, match=message):
            _ = source.lazy
    assert_array_equal(arr[1:10], data[1:10])
    assert_array_equal(await arr.async_array.getitem(slice(1, 10)), data[1:10])
    from zarr.experimental import gather, gather_async

    with pytest.raises(ImportError, match=message):
        gather([])
    with pytest.raises(ImportError, match=message):
        await gather_async([])
