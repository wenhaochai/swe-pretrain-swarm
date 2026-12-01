"""Fixed fit + four forked setup workers, no clocks in the training loop. See README."""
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

sys.path[:0] = [str(Path(__file__).parent/'recipe'), '/task']
import train as T


def main():
    parent, root = map(Path,sys.argv[1:3])
    n = int(sys.argv[3]) if len(sys.argv)>3 else 96
    assert n > 0 and n % 4 == 0
    spec = importlib.util.spec_from_file_location('parent_train',parent/'train.py')
    base = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(base)
    toks, offs = T.load_source_tokens(root/'train')
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:6])
    docs = np.random.default_rng(5455).choice(len(offs),n,replace=False)
    timing = [[],[]]
    expected = None
    for k in range(4):
        for j in (k%2,1-k%2):
            with tempfile.TemporaryDirectory() as tmp:
                start = time.perf_counter()
                dec = [base,T][j].SourceDecoder(root/'tokenizer/tokenizer.json')
                codec = T.fit_copy_tokenizer(toks,offs,dec,4096,32,5455,slice_toks=1024,max_mb=4)
                T._FUSED_SETUP_CTX = (toks,offs,dec,codec,T.ToolArgsTokenTagger(codec),docs,tmp)
                tasks = [(i,i*(n//4),(i+1)*(n//4)) for i in range(4)]
                with mp.get_context('fork').Pool(4) as pool:
                    rows = pool.map(T._fused_worker_pass1,tasks)
                timing[j].append(time.perf_counter()-start)
                codec.save(str(Path(tmp)/'tok.json'))
                keys = [(p.name,hashlib.sha256(p.read_bytes()).digest()) for p in sorted(Path(tmp).iterdir())]
                keys += [(lens.tobytes(),ph.tobytes(),sh.tobytes(),names) for _,lens,ph,sh,names in rows]
                if expected is None: expected=keys
                assert keys==expected
    print('four-worker fit + decode + retokenize + tag + hashes;',n,'docs; all products exact')
    print('seconds',timing,'median',list(map(statistics.median,timing)),flush=True)


if __name__ == '__main__':
    main()
