"""python -I bench.py PARENT_RECIPE /data; real train sessions, temporary outputs only."""
import hashlib
import importlib.util
from pathlib import Path
import statistics
import sys
import tempfile
import time

import numpy as np

recipe = Path(__file__).resolve().parent / 'recipe'
sys.path[:0] = [str(recipe), '/task']
import train as T
from source_bytes import PackedBytes


def main():
    spec = importlib.util.spec_from_file_location('parent_train', Path(sys.argv[1])/'train.py')
    parent = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(parent)
    root = Path(sys.argv[2])
    toks, offs = T.load_source_tokens(root/'train')
    dec = [c(root/'tokenizer/tokenizer.json') for c in (parent.SourceDecoder, T.SourceDecoder)]
    p = [b'', b'\xf0\x9f', b'\x8d\x93', b'\x00', b'\xff', b'\xce', b'\x94']
    pack = PackedBytes(p)
    for ids in ([], [0], [1,2], [1,3,2], [3,4,3], [5,6], [6,5,0]):
        assert pack.text(ids) == b''.join(p[i] for i in ids).decode('utf-8', 'replace')
    rng = np.random.default_rng(5454)
    docs = rng.choice(len(offs), 96, replace=False)
    n = int(sum(int(offs[d,1]-offs[d,0]) for d in docs))
    for d in docs:
        bounds = tuple(map(int, offs[d]))
        assert dec[0].decode_body(toks,*bounds) == dec[1].decode_body(toks,*bounds)
    times = [[], []]
    for k in range(6):
        for j in (k%2, 1-k%2):
            t = time.perf_counter()
            for d in docs:
                dec[j].decode_body(toks,*map(int,offs[d]))
            times[j].append(time.perf_counter()-t)
    print('exact texts/flags',len(docs),'source tokens',n,'median decoder Mtok/s',
          [n/statistics.median(s)/1e6 for s in times], flush=True)
    codec = T.fit_copy_tokenizer(toks, offs, dec[0], 4096, 32, 5454, slice_toks=1024, max_mb=4)
    tagger = T.ToolArgsTokenTagger(codec)
    times = [[], []]
    docs = docs[:16]
    with tempfile.TemporaryDirectory() as tmp:
        reference = None
        for k in range(6):
            for j in (k%2, 1-k%2):
                T._FUSED_SETUP_CTX = (toks,offs,dec[j],codec,tagger,docs,tmp)
                t = time.perf_counter()
                _, lens, ph, sh, names = T._fused_worker_pass1((0,0,len(docs)))
                times[j].append(time.perf_counter()-t)
                keys = tuple(hashlib.sha256((Path(tmp)/f).read_bytes()).digest() for f in ('tok_0.u16','cat_0.u8'))
                check = (keys, lens.tobytes(), ph.tobytes(), sh.tobytes(), names)
                if reference is None: reference = check
                assert check == reference
    print('exact worker outputs; source sessions',len(docs),'retokenized tokens',sum(lens),
          'median worker docs/s',[len(docs)/statistics.median(s) for s in times],flush=True)


if __name__ == '__main__':
    main()
