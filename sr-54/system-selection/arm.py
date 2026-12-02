"""Probe pinned training-source fragments, stopping before corpus retokenization."""
import hashlib
import inspect
import json
import os
from pathlib import Path
import sys
import textwrap
import time
from types import SimpleNamespace

import numpy as np

recipe_dir, output = sys.argv[1:]
sys.path[:0] = [recipe_dir, '/task']
import train as T


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    assert digest((Path(recipe_dir)/'train.py').read_bytes()) in {
        '09e44b1bc4485d8cbe0ddd4cfd632ec912dd3b81985f77cf2fcbf6c1a7e3d9cf',
        '1c277ddf505a9fda35c8a8dab1251b4740393ecff35a525e6e20e5964208c33b'}
    source = inspect.getsource(T.run_pre_cuda_fused_setup)
    def section(start,end):
        return compile(textwrap.dedent(source[source.index(start):source.index(end)]), '<pinned trainer>', 'exec')
    fit = section('        pre_hold_src =', '        ctok.save(')
    calibrate = section('        if 0 < args.max_steps', '        eff_workers =')
    select = section('            tc = max(', '\n\n        doc_indices =')
    indices = section('        doc_indices =', '        eff_workers =')
    sys.argv = [sys.argv[0], '--data', '/data', '--out', str(Path(output).parent)]
    args = T.parse(); assert args.seed == 0 and args.max_steps == 0 and args.target_vocab == 32768
    toks, offs = T.load_source_tokens('/data/train'); n = len(offs)
    ctx = dict(np=np,time=time,args=args,src_offs=offs,src_toks=toks,src_dec=T.SourceDecoder('/data/tokenizer/tokenizer.json'),
               fit_copy_tokenizer=T.fit_copy_tokenizer,n_total=n,n_workers=min(64,max(1,len(os.sched_getaffinity(0))-2)))
    exec(fit,ctx); codec=ctx['ctok']; codec.save(output)
    assert codec.vocab_size==32768 and codec.system_bodies and ctx['pre_hold_src']
    exec(calibrate,ctx)
    def index_hash(): return digest(ctx['doc_indices'].astype('<i8',copy=False).tobytes())
    live = dict(workers=ctx['n_workers'],encode_elapsed_s=ctx['tc'],n_use=ctx['n_use'],indices=index_hash())
    h=hashlib.sha256()
    for text in ctx['cal_texts']:
        data=text.encode(); h.update(len(data).to_bytes(8,'little')); h.update(data)
    rows=[]
    # Select on a common fictitious encode clock, including interior sampling and both clamps.
    ctx.update(tc0=0.,n_workers=64)
    for multiplier in (.5,1.25,3.):
        elapsed=multiplier*args.retok_max_s*ctx['cal_n']*64*.72/n
        ctx['time']=SimpleNamespace(perf_counter=lambda:elapsed)
        exec(select,ctx); exec(indices,ctx); rows.append([multiplier,ctx['n_use'],index_hash()])
    assert rows[0][1]==n and n>rows[1][1]>rows[2][1]==round(.55*n)
    print('RESULT '+json.dumps(dict(live=live,matched=rows,docs=n,cal_docs=ctx['cal_n'],
          cal_bytes=ctx['cal_bytes'],text_hash=h.hexdigest(),symbols=len(codec.system_bodies),
          pre_hold=len(ctx['pre_hold_src']),hold_hash=digest(np.array(sorted(ctx['pre_hold_src']),dtype='<i8').tobytes()))))


if __name__=='__main__': main()
