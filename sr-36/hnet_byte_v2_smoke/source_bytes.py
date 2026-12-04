"""Native PyArrow gather for SourceDecoder variable-length byte pieces (zero precomputed table).

Credits: sr-54/source-decode@22b7fd9a (nanotb/222, -39.5s wall, bit-identical UTF-8 across all 48,035 train docs).
"""
from itertools import accumulate

import numpy as np

try:
    import pyarrow as pa
    import pyarrow.compute as pc
    _HAS_PA = True
except Exception:
    pa = None
    pc = None
    _HAS_PA = False


class PackedBytes:
    """Fast contiguous byte-piece gather using Arrow large_binary + pc.take."""

    def __init__(self, pieces):
        self.pieces = pieces
        self.table = None
        if _HAS_PA:
            offsets = np.fromiter(accumulate(map(len, pieces), initial=0), dtype=np.int64)
            self.table = pa.Array.from_buffers(
                pa.large_binary(),
                len(pieces),
                [None, pa.py_buffer(offsets), pa.py_buffer(b"".join(pieces))],
            )

    def text(self, ids) -> str:
        n = len(ids)
        if n == 0:
            return ""
        if self.table is None:
            pb = self.pieces
            return b"".join(map(pb.__getitem__, ids.tolist() if hasattr(ids, "tolist") else ids)).decode(
                "utf-8", errors="replace"
            )
        idx = np.ascontiguousarray(ids, dtype=np.uint32)
        keys = pa.Array.from_buffers(pa.uint32(), len(idx), [None, pa.py_buffer(idx)])
        values = pc.take(self.table, keys, boundscheck=True)
        _, offsets, data = values.buffers()
        end = int(np.frombuffer(offsets, dtype=np.int64, count=len(idx) + 1)[-1])
        return str(memoryview(data)[:end], "utf-8", "replace")

    def raw_bytes(self, ids) -> bytes:
        """Return exact concatenated UTF-8 bytes for `ids` with zero Python str decode/encode."""
        n = len(ids)
        if n == 0:
            return b""
        if self.table is None:
            pb = self.pieces
            return b"".join(map(pb.__getitem__, ids.tolist() if hasattr(ids, "tolist") else ids))
        idx = np.ascontiguousarray(ids, dtype=np.uint32)
        keys = pa.Array.from_buffers(pa.uint32(), len(idx), [None, pa.py_buffer(idx)])
        values = pc.take(self.table, keys, boundscheck=True)
        _, offsets, data = values.buffers()
        end = int(np.frombuffer(offsets, dtype=np.int64, count=len(idx) + 1)[-1])
        return bytes(memoryview(data)[:end])
