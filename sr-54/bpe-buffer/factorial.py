"""Train-only 2x2: source decoder x output buffer. Run next to recipe/, see README."""
import hashlib
import importlib.util
import multiprocessing as mp
import os
from pathlib import Path
import statistics
import sys
import tempfile
import time

import numpy as np

root = Path(__file__).resolve().parent
sys.path[:0] = [str(root/'recipe'),'/task']
import train as packed
from bpe_buffer import worker_encoder


def main():
    old, data = map(Path,sys.argv[1:3]); n=int(sys.argv[3]) if len(sys.argv)>3 else 192
    assert n>0 and n%4==0
    spec=importlib.util.spec_from_file_location('old_worker',old/'train.py')
    base=importlib.util.module_from_spec(spec);sys.modules[spec.name]=base;spec.loader.exec_module(base)
    toks,offs=packed.load_source_tokens(data/'train')
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:6])
    docs=np.random.default_rng(5458).choice(len(offs),n,replace=False)
    orders=((0,1,3,2),(1,2,0,3),(2,3,1,0),(3,0,2,1))
    timing=[[] for _ in range(4)];expected=None
    for order in orders:
        for j in order:
            loader=(base,packed)[j//2];worker=(base,packed)[j%2]
            with tempfile.TemporaryDirectory() as tmp:
                start=time.perf_counter()
                dec=loader.SourceDecoder(data/'tokenizer/tokenizer.json')
                codec=packed.fit_copy_tokenizer(toks,offs,dec,4096,32,5458,slice_toks=1024,max_mb=4)
                worker._FUSED_SETUP_CTX=(toks,offs,dec,codec,packed.ToolArgsTokenTagger(codec),docs,tmp)
                tasks=[(i,i*(n//4),(i+1)*(n//4)) for i in range(4)]
                with mp.get_context('fork').Pool(4) as pool:
                    rows=pool.map(worker._fused_worker_pass1,tasks)
                timing[j].append(time.perf_counter()-start)
                codec.save(str(Path(tmp)/'tokenizer.json'))
                key=[(p.name,hashlib.file_digest(p.open('rb'),'sha256').digest()) for p in sorted(Path(tmp).iterdir())]
                key += [(ln.tobytes(),ph.tobytes(),sh.tobytes(),repo) for _,ln,ph,sh,repo in rows]
                if expected is None:expected=key
                assert expected==key
                for s in ['', '\x00','a\udc80b', ' 😀 é\n',''.join(codec.special_tokens),'z'*4096]:
                    assert list(worker_encoder(codec)(s))==codec.encode(s)
        print('finished exact block',order,flush=True)
    print('arms: old/list, old/buffer, packed/list, packed/buffer; docs',n,'source tokens',sum(int(offs[i,1]-offs[i,0]) for i in docs),flush=True)
    print('seconds', timing, 'medians',list(map(statistics.median,timing)),flush=True)


if __name__=='__main__':main()
