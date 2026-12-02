"""CPU diagnostic; never part of the train payload."""
import os
import sys
from pathlib import Path
for name in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'RAYON_NUM_THREADS'):
    os.environ[name] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
sys.path.insert(0, str(Path(__file__).resolve().parent / 'recipe'))
import numpy as np
import train as tr
tr.torch.set_num_threads(1)

def check(roles, offs, T, epoch, hashes, shard, keep):
    pack = tr.pack_epoch_sharded_bins
    kwargs = dict(offs=offs, T=T, shard_of=shard, eff_shards=2, resampler=keep,
                  sess_hashes=hashes, one_win_per_sess=True, ctx_warmup=T // 4, epoch=epoch)
    a, ba, ca = pack(**kwargs)
    b, bb, cb = pack(**kwargs, crop_roles=roles)
    assert ba == bb and np.array_equal(ca, cb)
    def score(seg):
        _, lo, hi, warm = seg
        return np.isin(roles[lo+max(1,warm):hi], (6,7)).sum()
    old = {}; new = {}; changed = 0
    for x,y in zip(a,b,strict=True):
        assert [i[0] for i in x] == [i[0] for i in y]
        for i,j in zip(x,y,strict=True):
            doc,lo,hi,sf = j
            assert offs[doc,0] <= lo < hi <= offs[doc,1] and hi-lo == i[2]-i[1]
            old[doc]=i; new[doc]=j; changed += i != j
            if epoch % 2 == 0: assert score(j) >= score(i)
    return old,new,changed,sum(map(score,old.values())),sum(map(score,new.values()))

def exercise(roles,offs,T,epochs):
    idx=np.arange(len(offs)); hashes=np.random.default_rng(42).integers(0,2**31,len(idx))
    for ep in range(0,epochs,2):
        a,b,changed,left,right=check(roles,offs,T,ep,hashes,idx%2,None)
        c,d,_,_,_=check(roles,offs,T,ep+1,hashes,idx%2,None)
        for doc in a: assert sorted((a[doc],c[doc]))==sorted((b[doc],d[doc]))
        if ep==0: print(f'T={T} sessions={len(idx)} switched={changed} parent_args={left} treatment_args={right}',flush=True)

if __name__=='__main__':
    rng=np.random.default_rng(12)
    for T in (15,16,32):
        lens=np.arange(1,8*T+2); ends=lens.cumsum(); offs=np.stack((ends-lens,ends),axis=1)
        exercise(rng.integers(0,9,size=ends[-1],dtype=np.uint8),offs,T,8)
    offs=np.array([[0,200]])
    for ep in range(8):
        old,new,*_=check(np.zeros(200,dtype=np.uint8),offs,32,ep,np.array([7]),np.array([0]),None)
        assert old==new
    if '--train-panel' in sys.argv:
        toks,offs=tr.load_source_tokens('/data/train'); tok=Path('/data/tokenizer/tokenizer.json'); dec=tr.SourceDecoder(str(tok if tok.exists() else Path('/data/tokenizer.json')))
        ctok=tr.fit_copy_tokenizer(toks,offs,dec,target_vocab=32768,fit_docs=96,seed=1337,slice_toks=4096,max_mb=8.0,tc_frac=0.1)
        tagger=tr.ToolArgsTokenTagger(ctok); tags=[]
        for i in np.linspace(0,len(offs)-1,128,dtype=int):
            lo,hi=map(int,offs[i]); src=toks[lo:hi]; has_bos=src[0]==dec.bos_id; has_eos=src[-1]==dec.eos_id
            body=src[int(has_bos):len(src)-int(has_eos)]; text=b''.join(dec.pb[int(j)] for j in body).decode('utf-8',errors='replace'); ids=ctok.encode(text)
            seq=np.array(([ctok.bos_id] if has_bos else [])+list(ids),dtype=np.int64)
            roles=tagger.tag_session_slice(seq,0,len(seq)+int(has_eos)); tags.append(roles)
        lens=np.array(list(map(len,tags))); ends=lens.cumsum(); offs=np.stack((ends-lens,ends),axis=1)
        for T in (16384,32768): exercise(np.concatenate(tags),offs,T,2)
