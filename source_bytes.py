"""Native gather for SourceDecoder's variable-length byte pieces; fork-safe across multiprocessing.Pool."""
import os
from itertools import accumulate

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc


class PackedBytes:
    def __init__(self, pieces):
        self._pieces = pieces
        self._offsets = np.fromiter(accumulate(map(len, pieces), initial=0), dtype=np.int64)
        self._blob = b"".join(pieces)
        self._pid = None
        self.table = None

    def _ensure_table(self):
        pid = os.getpid()
        if self.table is None or self._pid != pid:
            try:
                pa.set_cpu_count(1)
                pa.set_io_thread_count(1)
            except Exception:
                pass
            self.table = pa.Array.from_buffers(
                pa.large_binary(),
                len(self._pieces),
                [None, pa.py_buffer(self._offsets), pa.py_buffer(self._blob)],
            )
            self._pid = pid

    def text(self, ids):
        self._ensure_table()
        idx = np.ascontiguousarray(ids, dtype=np.uint32)
        keys = pa.Array.from_buffers(pa.uint32(), len(idx), [None, pa.py_buffer(idx)])
        values = pc.take(self.table, keys, boundscheck=True)
        _, offsets, data = values.buffers()
        end = np.frombuffer(offsets, dtype=np.int64, count=len(idx) + 1)[-1]
        return str(memoryview(data)[:end], "utf-8", "replace")
