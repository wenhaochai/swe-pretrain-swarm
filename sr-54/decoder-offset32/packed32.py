"""Use small Arrow offsets only when both table and gather provably fit."""
from itertools import accumulate

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc


class PackedBytes:
    def __init__(self, pieces, *, small_limit=(1 << 31)-1):
        if not 0 <= small_limit <= (1 << 31)-1:
            raise ValueError('invalid offset limit')
        offsets = np.fromiter(accumulate(map(len, pieces), initial=0), dtype=np.int64)
        self.max_piece = max(map(len, pieces), default=0)
        self.small_limit = small_limit
        data = pa.py_buffer(b''.join(pieces))
        self.wide = pa.Array.from_buffers(pa.large_binary(), len(pieces), [None, pa.py_buffer(offsets), data])
        self.small = None
        if offsets[-1] <= small_limit:
            self.small = pa.Array.from_buffers(pa.binary(), len(pieces), [None, pa.py_buffer(offsets.astype(np.int32)), data])

    def text(self, ids):
        idx = np.ascontiguousarray(ids, dtype=np.uint32)
        keys = pa.Array.from_buffers(pa.uint32(), len(idx), [None, pa.py_buffer(idx)])
        narrow = self.small is not None and len(idx) * self.max_piece <= self.small_limit
        values = pc.take(self.small if narrow else self.wide, keys, boundscheck=True)
        _, offsets, data = values.buffers()
        end = np.frombuffer(offsets, dtype=np.int32 if narrow else np.int64, count=len(idx)+1)[-1]
        return str(memoryview(data)[:end], 'utf-8', 'replace')
