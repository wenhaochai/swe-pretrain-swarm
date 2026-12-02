"""Actual sr-53 Python/base vs packed/mixin preparation. No persistent fitted products."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'system-role-worker'))
from bench import T, phase
from source_bytes import PackedBytes


def main():
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:6])
    original = HERE.parents[1]/'sr-53/system-body-token/train.py'
    assert hashlib.sha256(original.read_bytes()).hexdigest() == '09e44b1bc4485d8cbe0ddd4cfd632ec912dd3b81985f77cf2fcbf6c1a7e3d9cf'
    spec = importlib.util.spec_from_file_location('sr53_train',original)
    base = importlib.util.module_from_spec(spec); spec.loader.exec_module(base)
    toks,offs=T.load_source_tokens('/data/train'); ids=np.linspace(0,len(offs)-1,384,dtype=np.int64)
    arms=[]; serialized=None
    with tempfile.TemporaryDirectory() as tmp:
        for i,m in enumerate((base,T)):
            dec=m.SourceDecoder('/data/tokenizer/tokenizer.json')
            tok=m.fit_copy_tokenizer(toks,offs,dec,32768,2800,0,slice_toks=4096,max_mb=48,tc_frac=.1)
            path=Path(tmp)/f'{i}.json'; tok.save(str(path)); raw=path.read_bytes()
            if serialized is None: serialized=raw
            assert raw==serialized and tok.vocab_size==32768 and tok.system_bodies
            arms.append((dec,tok,m.ToolArgsTokenTagger(tok)))
            print('fitted arm',i,flush=True)
        assert isinstance(arms[1][0].decode_pieces.__self__,PackedBytes)
        hits=0
        for lo,hi in offs[ids[::8]]:
            texts=[arm[0].decode_body(toks,int(lo),int(hi)) for arm in arms]; assert texts[0]==texts[1]
            text=texts[0][0]; encoded=[arm[1].encode(text) for arm in arms]; assert encoded[0]==encoded[1]
            assert all(arm[1].decode(encoded[0])==text for arm in arms)
            hits+=sum(encoded[0].count(t) for t in arms[0][1].system_bodies.values())
        assert hits
        print(json.dumps(dict(sha256=hashlib.sha256(serialized).hexdigest(),symbols=len(arms[0][1].system_bodies),hits=hits,checked=48)),flush=True)
        ref=None
        for pair in range(4):
            for i in (pair%2,1-pair%2):
                row,names=phase(toks,offs,*arms[i],ids)
                key=(row['hashes'],row['tokens'],names)
                if ref is None: ref=key
                assert key==ref
                print(json.dumps(dict(pair=pair,arm=i,**row)),flush=True)


if __name__=='__main__': main()
