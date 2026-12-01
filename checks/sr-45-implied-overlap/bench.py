"""Two balanced timing passes of an exact suffix-extension change."""
import argparse
import gc
from importlib.util import spec_from_file_location,module_from_spec
import json
from pathlib import Path
import sys
import time
import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'sr-45-compact-trigrams'))
from check import SourceDecoder,fit_copy_tokenizer,bpb,exact
def load(name):
    spec=spec_from_file_location(name,HERE.parents[1]/'sr-45'/name/'rendercopy.py');mod=module_from_spec(spec);spec.loader.exec_module(mod);return mod

scalar=load('plain-twenty');block=load('implied-overlap')
MODS=(scalar,block)


def edges(tok):
    # Distinct ordinary tokens make the suffix length for candidate z unambiguous.
    ordinary=[i for i in range(len(tok.pb)) if i not in tok.special_tokens.values() and i not in (tok.eos_id,tok.bos_id)][:160];seq=ordinary[:130];z=ordinary[-1];call=tok.special_tokens['<tool_call>']; tested=[]
    for n in (1,2,3,4,5,11,12,13,19,20,21,119,120,121,129):
        x=seq[:n]+[z,call]+seq[:n]; a=block.candidates(x,tok);exact(a,scalar.candidates(x,tok));p,c,f=a;sel=(p==len(x)-1);k=(c[sel][0]==z)&(f[sel][0,:,0]!=0);assert k.sum()==1 and f[sel][0,k,1].item()==np.float32(np.log1p(min(n,120)))
        cut=len(x)-2;exact(block.candidates(x[:cut],tok),[v[p<cut] for v in a]);twice=block.candidates(x+[tok.eos_id]+x,tok);ix=twice[0]>len(x);exact((twice[0][ix]-len(x)-1,twice[1][ix],twice[2][ix]),a);tested.append(n)
    a,b,c,d=seq[:4];end=tok.special_tokens['</tool_call>']
    # Force >30 identical trigram keys and interleave matches of lengths 1 and 2.
    x=([a,b,c,z]+[a,d,c,a]+[d,b,c,b])*38+[call,a,b,c,end]
    # Separate rendered streams (escaped text and gutter-stripped view), followed by a query.
    x+=tok.encode('<tool_response>2\tline "foo"\n3\tline "bar"\n</tool_response><think>line "foo"\n</think><tool_call>'+('line \\"foo\\"\\n'*4)+'</tool_call>')
    p,cs,fs=block.candidates(x,tok);exact((p,cs,fs),scalar.candidates(x,tok));assert (fs[:,:,2]>0).any() and (fs[:,:,1]>0).any()
    for cut in range(1,len(x)+1):exact(block.candidates(x[:cut],tok),[v[p<cut] for v in (p,cs,fs)])
    twice=block.candidates(x+[tok.eos_id]+x,tok);keep=twice[0]>len(x);exact((twice[0][keep]-len(x)-1,twice[1][keep],twice[2][keep]),(p,cs,fs))
    return dict(lengths=tested,eviction_rendered_prefixes=len(x))


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--report',type=Path,required=True);a=ap.parse_args();src=Path('/data');off=np.load(src/'train/offsets.npy');t=np.memmap(src/'train/tokens.bin',dtype=np.uint32,mode='r');dec=SourceDecoder(str(src/'tokenizer/tokenizer.json'));lengths=off[:,1]-off[:,0];pool=np.flatnonzero((lengths>=32768)&(lengths<=65536));ref=json.loads((HERE.parent/'sr-45-copy-depth/long_sessions.json').read_text());assert len(pool)==ref['pool_size']
    tok=fit_copy_tokenizer(t,off,dec,target_vocab=8192,fit_docs=64,seed=991,exclude_src_set=set(pool),slice_toks=2048);boundaries=edges(tok);windows=[];passes=[]
    for doc in ref['docs']:
        text=dec.decode_body(t,*map(int,off[doc['source_id']]))[0];ids=tok.encode(text);assert len(ids)==doc['model_length']
        for lo,hi,_,pre in bpb.plan(len(ids),32767,tok.bos_id,ids[0]):windows.append(np.array(([tok.bos_id] if pre else [])+ids[lo:hi]))
    for mod in MODS:mod.candidates(windows[0],tok)
    for rep in range(2):
        dt=[];nr=0
        for i,x in enumerate(windows):
            pair=[None,None];elapsed=[0.,0.]
            for j in ((0,1) if (i+rep)%2==0 else (1,0)):
                gc.collect();start=time.perf_counter();pair[j]=MODS[j].candidates(x,tok);elapsed[j]=time.perf_counter()-start
            exact(*pair);nr+=len(pair[0][0]);dt.append(elapsed);del pair
        assert (len(windows),nr)==(42,164938);total=np.sum(dt,0);passes.append(dict(seconds=total.tolist(),ratio=float(total[1]/total[0]),times=dt));print(rep,total,flush=True)
    res=dict(windows=len(windows),candidate_rows=nr,verified_lengths=boundaries,passes=passes)
    with a.report.open('x') as f:json.dump(res,f,indent=2);f.write('\n')


if __name__=='__main__':main()
