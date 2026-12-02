"""Matched codecs from one fresh train-only fit; no persisted tokenizer products."""
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import numpy as np

HERE=Path(__file__).resolve().parent
MODEL='sr-53/macro-static-trunk/recipe/model.py'
sys.path.insert(0,str((HERE.parents[1]/MODEL).parent)); import train as T


def main(tmp):
    base=tmp/'parent.py'; base.write_bytes(subprocess.check_output(['git','-C',str(HERE),'show','b16c18d1:'+MODEL]))
    spec=importlib.util.spec_from_file_location('parent_model',base); mod=importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    src,off=T.load_source_tokens('/data/train'); dec=T.SourceDecoder('/data/tokenizer/tokenizer.json'); held=set(np.random.default_rng((0,9911)).choice(len(off),min(128,len(off)//8),replace=False))
    tok=T.fit_copy_tokenizer(src,off,dec,4096,96,0,exclude_src_set=held,slice_toks=1024,max_mb=4)
    path=tmp/'tok.json'; tok.save(str(path)); codecs=[mod.CopyTikTok.load(str(path)),T.M.CopyTikTok.load(str(path))]
    assert tok.system_bodies; body=next(iter(tok.system_bodies)); hdr=T.M.SYSTEM_HEADER; eot='<|eot_id|>'; bos='<|begin_of_text|>'
    cases=['','abc','\t🧑🏽‍💻\\"','a'+hdr+body+eot, hdr+body+eot, bos+hdr+body+eot+'汉字',hdr+body+'?'+eot,hdr+body,hdr+body+eot+hdr+body+eot]
    subset=np.linspace(0,len(off)-1,12,dtype=int); texts=[dec.decode_body(src,*map(int,off[i]))[0] for i in subset]; samples=cases+texts
    for s in samples:
        a,b=[c.encode(s) for c in codecs]; assert a==b and codecs[0].decode(a)==s==codecs[1].decode(b)
        assert codecs[0].token_offsets(s)==codecs[1].token_offsets(s)
    for inputs in ([],cases+cases,texts+cases):
        for threads in (1,3):
            a,b=[c.encode_batch(inputs,num_threads=threads) for c in codecs]; assert a==b==[codecs[0].encode(s) for s in inputs]
            assert len({id(seq) for seq in b})==len(b)
            if b: b[0].append(-1); assert codecs[1].encode_batch(inputs,num_threads=threads)==a
    counts=[len(codecs[0].encode(s)) for s in texts]; times={}
    for mode in ('single','batch','codec'):
        def run(c):
            if mode=='batch': return sum(map(len,c.encode_batch(texts,num_threads=1)))
            total=0
            for s in texts:
                ids=c.encode(s); total+=len(ids)
                if mode=='codec':
                    offsets=c.token_offsets(s); decoded=c.decode(ids); assert len(offsets)==len(ids) and decoded==s
            return total
        rows=[]
        for k in range(6):
            row=[None,None]
            for j in (k%2,1-k%2):
                wall,cpu=time.perf_counter_ns(),time.process_time_ns(); n=run(codecs[j]); row[j]=[(time.perf_counter_ns()-wall)/1e6,(time.process_time_ns()-cpu)/1e6]; assert n==sum(counts)
            rows.append(row)
        times[mode]=rows
    print(json.dumps(dict(docs=len(texts),ids=sum(counts),macro_hits=sum(bool(tok._split_system(s)[0]) for s in texts),body_symbols=len(tok.system_bodies),times_ms=times)),flush=True)


if __name__=='__main__':
    with tempfile.TemporaryDirectory() as tmp: main(Path(tmp))
