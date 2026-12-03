"""Isolate the CE kernel cost on synthetic BF16 projection rows; not trainer throughput.

Usage: python -IB time_kernel.py <materialized-recipe> [--rows 16384]
Run on one H100. Each arm gets the same logits, targets, mask and bias. Copies
are outside the event interval; warm both variants before the balanced pairs.
"""
import argparse
import importlib.util
import json
import statistics
import sys
from pathlib import Path
import torch


def read_module(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    return m


def run(root, n):
    assert n > 0 and torch.cuda.is_available() and 'H100' in torch.cuda.get_device_name()
    v = 32768; dev = 'cuda'; torch.manual_seed(517)
    donor = Path(__file__).resolve().parent.parent/'inkling2-unloop24-args8-60m/recipe'
    sys.path.insert(0, str(root.resolve()))
    a = read_module(donor/'cuda_kernels.py', 'base_kern')
    b = read_module(root/'cuda_kernels.py', 'treat_kern')
    assert a._DENSE_CE_ONLINE_BF16_INPLACE_SOURCE != b._DENSE_CE_ONLINE_BF16_INPLACE_SOURCE
    info = [m.get_dense_bf16_ce_kernel(v) for m in (a,b)]
    assert all(pair and pair[1] == v for pair in info)
    raw = torch.randn((n,v), dtype=torch.bfloat16, device=dev); buf = torch.empty_like(raw)
    left = torch.randint(v, (n,), device=dev); target = torch.randint_like(left, v); alt = torch.randint_like(left, v)
    # Distinct labels per row; exercise all 32 active slots (not fitted occupancy).
    labels = ((torch.randint(v,(v,1),device=dev) + 983*torch.arange(32,device=dev)) % v).int()
    values = torch.rand((v,32),device=dev)*3
    bias = torch.randn(v,device=dev); w = torch.ones(n,device=dev); w[::4] = 0
    mask = torch.ones_like(w); mask[::4] = 0; inv = w.sum().reciprocal(); beta = torch.tensor(.1,device=dev)
    tail = (target,alt,w,mask,inv,beta,torch.empty_like(w),torch.empty_like(w))
    abi = [(buf,bias,*tail),(buf,bias,left,labels,values,*tail)]
    events = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    def one(arm):
        buf.copy_(raw); events[0].record()
        info[arm][0]((n,1,1),(256,1,1),abi[arm],shared_mem=v*2)
        events[1].record(); events[1].synchronize()
        return events[0].elapsed_time(events[1])
    for arm in (0,1,1,0): one(arm)
    pairs = []
    for i in range(8):
        order = (0,1) if i%2==0 else (1,0); times = [None,None]
        for arm in order: times[arm] = one(arm)
        pairs.append(times)
    med = [statistics.median(p[i] for p in pairs) for i in (0,1)]
    print(json.dumps(dict(device=torch.cuda.get_device_name(),rows=n,vocab=v,active_slots=32,zero_weight_fraction=.25,
        times_ms_control_treat=pairs,median_ms=med,paired_treat_over_control=statistics.median(b/a for a,b in pairs),
        kernel_only=True)))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('root',type=Path);ap.add_argument('--rows',type=int,default=16384)
    args=ap.parse_args();run(args.root,args.rows)
