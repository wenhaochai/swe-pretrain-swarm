"""Native PyArrow gather for SourceDecoder's variable-length byte pieces (`sr-54/source-decode@22b7fd9a`, auto/222)."""
from itertools import accumulate

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc


class PackedBytes:
    def __init__(self, pieces):
        offsets = np.fromiter(accumulate(map(len, pieces), initial=0), dtype=np.int64)
        self.table = pa.Array.from_buffers(
            pa.large_binary(),
            len(pieces),
            [None, pa.py_buffer(offsets), pa.py_buffer(b"".join(pieces))],
        )

    def text(self, ids):
        idx = np.ascontiguousarray(ids, dtype=np.uint32)
        keys = pa.Array.from_buffers(pa.uint32(), len(idx), [None, pa.py_buffer(idx)])
        values = pc.take(self.table, keys, boundscheck=True)
        _, offsets, data = values.buffers()
        end = np.frombuffer(offsets, dtype=np.int64, count=len(idx) + 1)[-1]
        return str(memoryview(data)[:end], "utf-8", "replace")
