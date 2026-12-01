"""CPU operation-only benchmark at the actual vocabulary and context sizes.
Not a GPU latency prediction. No checkpoint or data access. Usage: python -I bench_apply.py
"""
import statistics
import sys
import time
from pathlib import Path

import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent/'recipe'))
from tool_prior import apply, runs


class Tok:
    pb = [b'x',b'<tool_call>',b'</tool_call>',b'<eos>',b'<|eot_id|>',b'{"name": "test", "arguments": ',b'{}']
    eos_id = 3
    def token_to_id(self,s): return self.pb.index(s.encode())


def main():
    torch.set_num_threads(2); t = Tok(); L = V = 32768
    ids = torch.zeros((1,L),dtype=torch.long)
    # 32 calls of 128 corrected rows, total 12.5% synthetic duty cycle.
    for a in range(0,L,1024):
        ids[0,a:a+2] = torch.tensor([1,5]); ids[0,a+2:a+129] = 6; ids[0,a+129] = 2
    bias = torch.linspace(-.375,.375,V)
    table = {'test':bias}; out = torch.zeros(1,L,V)
    intervals = list(runs(ids.numpy()[0],t)); corrected = sum(b-a for a,b,_ in intervals)
    assert len(intervals)==32 and corrected==4096
    trials = []
    for k in range(7):
        t0 = time.perf_counter(); apply(out,ids,t,table); dt = time.perf_counter()-t0
        if k: trials.append(dt)
    # Exhaustive row-boundary verification; no second dense output is allocated.
    mask = torch.zeros(L,dtype=torch.bool)
    for a,b,_ in intervals: mask[a:b] = True
    assert torch.allclose(out[0,:,0],mask*(-.375*7)) and torch.allclose(out[0,:,-1],mask*(.375*7))
    print(f'shape=1x{L}x{V} ranges={len(intervals)} corrected={corrected} read_write_GiB={corrected*V*8/2**30:.3f} warm_median_s={statistics.median(trials):.4f} warm_range_s={[round(min(trials),4),round(max(trials),4)]}')


if __name__=='__main__': main()
