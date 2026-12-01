"""Differential check of each complete training document. No derived files written."""
import hashlib
import importlib.util
from pathlib import Path
import sys
import time

HERE = Path(__file__).resolve().parent
CAND = HERE.parent/'source-decode/recipe'
PARENT = HERE.parents[1]/'sr-30/exp01-fastsetup-hybrid-multiscale-ptr-900s/train.py'


def main():
    for path, sha in [(PARENT,'dd3470f03e2af78994e84fb503122ff09ebf54e20f07ad224d9bd2e922b2d681'),
                      (CAND/'train.py','93dd32d417625ff4493d167d9bfb2e3fda20ba796e620dbd977a8d602a183e4f'),
                      (CAND/'source_bytes.py','9109536dfa4994f699cc72e7b8423f6c9e15f6f85d4f081e5ebae4a832d16468')]:
        assert hashlib.sha256(path.read_bytes()).hexdigest() == sha
    sys.path[:0] = [str(CAND), '/task']
    import train
    from source_bytes import PackedBytes
    spec = importlib.util.spec_from_file_location('parent_train', PARENT)
    parent = importlib.util.module_from_spec(spec); spec.loader.exec_module(parent)
    dec = [m.SourceDecoder('/data/tokenizer/tokenizer.json') for m in (parent, train)]
    toks, offs = train.load_source_tokens('/data/train')
    pos = 0; wall = [0,0]; cpu = [0,0]; started = time.perf_counter()
    for i,(lo,hi) in enumerate(offs):
        lo,hi = int(lo),int(hi)
        assert pos == lo and lo <= hi <= len(toks), ('offset',i)
        out = [None,None]
        for j in (i%2,1-i%2):
            w = time.perf_counter_ns(); c = time.process_time_ns()
            out[j] = dec[j].decode_body(toks,lo,hi)
            cpu[j] += time.process_time_ns()-c; wall[j] += time.perf_counter_ns()-w
        assert out[0] == out[1], ('mismatch at train session',i)
        del out
        pos = hi
        if (i+1)%4096 == 0: print('checked',i+1,'of',len(offs),'source tokens',pos,flush=True)
    assert pos == len(toks) and isinstance(dec[1].decode_pieces.__self__, PackedBytes)
    print('exact documents',len(offs),'source tokens',pos,'wall seconds',[x/1e9 for x in wall],
          'CPU seconds',[x/1e9 for x in cpu],'scan seconds',time.perf_counter()-started,flush=True)


if __name__ == '__main__': main()
