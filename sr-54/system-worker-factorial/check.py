"""Cross two source decoders with two role taggers on a shared fitted tokenizer."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys

import numpy as np

here = Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'system-role-worker'))
from bench import T, phase
from source_bytes import PackedBytes


def main():
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:6])
    path = here.parents[1]/'sr-53/system-body-token/train.py'
    assert hashlib.sha256(path.read_bytes()).hexdigest() == '09e44b1bc4485d8cbe0ddd4cfd632ec912dd3b81985f77cf2fcbf6c1a7e3d9cf'
    spec = importlib.util.spec_from_file_location('parent_train',path)
    parent = importlib.util.module_from_spec(spec); spec.loader.exec_module(parent)
    toks,offs = T.load_source_tokens('/data/train')
    ids = np.linspace(0,len(offs)-1,384,dtype=np.int64)
    dec = [m.SourceDecoder('/data/tokenizer/tokenizer.json') for m in (parent,T)]
    hold = set(map(int,np.random.default_rng((0,9911)).choice(len(offs),size=min(128,len(offs)//8),replace=False)))
    codec = T.fit_copy_tokenizer(toks,offs,dec[1],32768,2800,0,exclude_src_set=hold,slice_toks=4096,max_mb=48,tc_frac=.1)
    assert isinstance(dec[1].decode_pieces.__self__,PackedBytes) and codec.vocab_size==32768 and codec.system_bodies
    tags = [m.ToolArgsTokenTagger(codec) for m in (parent,T)]
    orders = [(0,1,3,2),(1,2,0,3),(2,3,1,0),(3,0,2,1)]
    assert all(len(set(pos))==4 for pos in zip(*orders))
    assert len({pair for order in orders for pair in zip(order,order[1:])})==12
    ref = None
    for block,order in enumerate(orders):
        for position,arm in enumerate(order):
            packed,role = arm&1,arm>>1
            row,names = phase(toks,offs,dec[packed],codec,tags[role],ids)
            key = row['hashes'],row['tokens'],names
            if ref is None: ref=key
            assert key==ref
            print(json.dumps(dict(block=block,position=position,arm=arm,packed=packed,role=role,**row)),flush=True)


if __name__=='__main__': main()
