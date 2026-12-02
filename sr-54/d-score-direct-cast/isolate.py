"""Separate GEMM and destination assignment from the full projection measurement."""
import json
from pathlib import Path
import sys
import tempfile

import torch

def main(out):
    torch.set_num_threads(1); torch.set_num_interop_threads(1); torch.manual_seed(54)
    h = torch.randn(4096,64).bfloat16(); w = torch.randn(2048,64).bfloat16()
    tile = h @ w.T; dest = torch.empty_like(tile,dtype=torch.float32)
    rows = []
    with tempfile.TemporaryDirectory() as td:
        for arm in ('gemm','stock_copy','direct_copy','direct_copy','stock_copy','gemm'):
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],profile_memory=True) as prof:
                if arm == 'gemm': r = h @ w.T
                elif arm == 'stock_copy': dest[:] = tile.float()
                else: dest[:] = tile
            path = Path(td)/'trace.json'
            prof.export_chrome_trace(str(path))
            events = [e for e in json.loads(path.read_text())['traceEvents'] if e.get('name')=='[memory]' and e['args']['Device Type']==0]
            live = peak = 0
            for e in sorted(events,key=lambda e:e['ts']):
                live += e['args']['Bytes']; peak = max(live,peak); assert live>=0
            if arm=='gemm': assert torch.equal(r,tile); del r
            else: assert torch.equal(dest,tile.float())
            rows.append(dict(arm=arm,peak=peak,retained=live,events=len(events)))
    assert rows[:3] == rows[3:][::-1]
    with out.open('x') as f: json.dump(rows,f,indent=1)
    print(rows)


if __name__=='__main__':
    if not __debug__: raise RuntimeError('assertions required')
    main(Path(sys.argv[1]))
