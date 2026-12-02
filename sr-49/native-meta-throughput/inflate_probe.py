"""Optimistic sequential Arrow inflate-only control: 80s cap, no JSON or TSV."""
import sys
import time
start = time.monotonic()
import json
from pathlib import Path
import pyarrow as pa

view = sys.argv[1]
if view not in ('sessions', 'traces'): raise SystemExit('invalid view')
path = Path('/data/train') / (view + '.jsonl.gz')
if path.resolve() != path: raise SystemExit('redirected input')
raw_bytes = 0
eof = False
with pa.OSFile(str(path), 'rb') as src, pa.input_stream(src, compression='gzip') as stream:
    while time.monotonic()-start < 80:
        data = stream.read_buffer(4 << 20)
        if not len(data):
            eof = True
            break
        raw_bytes += len(data)
    consumed = src.tell()  # includes compressed read-ahead
print(json.dumps(dict(view=view, eof=eof, returned_uncompressed_bytes=raw_bytes,
                      compressed_read_ahead_position=consumed, compressed_size=path.stat().st_size,
                      wall_s=round(time.monotonic()-start,3))))
