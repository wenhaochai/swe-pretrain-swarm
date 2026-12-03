"""External CPU checks, not included in the recipe."""
import hashlib,importlib.util,json,sys
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent;src=here/'recipe';stock=here.parent/'dataref-v2-control15'/'recipe';sys.path[:0]=[str(src),'/task'];import train as M

def private(path,name):
    sp=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);return m

def plans():
    old=private(stock/'train.py','reference_packer');rng=np.random.default_rng(51);lens=np.array([7,9,32,47,64,87,128,201,601]);edges=np.r_[0,lens.cumsum()];offs=np.stack([edges[:-1],edges[1:]],axis=1);cats=rng.integers(0,9,int(edges[-1]),dtype=np.uint8);ids=rng.integers(1,32,len(cats));ids[::19]=0;choice=(cats,ids,0);hashes=np.arange(len(lens))*11;shards=hashes%3;changed=0
    for T in (32,64):
        for ep in (0,1,4):
            for jitter in (False,True):
                for ow,adaptive in ((True,False),(False,True),(False,False)):
                    for nsh in (1,3):
                        args=(offs,T,shards,nsh,None,hashes,ow,8,ep);kw=dict(win_jitter=jitter,adaptive_multi_win=adaptive);a,sa,ca=old.pack_epoch_sharded_bins(*args,**kw);b,sb,cb=M.pack_epoch_sharded_bins(*args,choice=choice,**kw);assert sa==sb and np.array_equal(ca,cb);assert len(a)==len(b)
                        for x,y in zip(a,b):
                            if not ow or (ep and jitter) or len(x)!=1 or lens[x[0][0]]<=T:assert x==y;continue
                            d,lo,hi,warm=x[0];s,e=offs[d];n=(e-s-T+T//2-1)//(T//2)+1;i=(ep+hashes[d])%n;j=(i+n//2)%n;alt=s if j==0 else e-T if j==n-1 else s+j*(T//2);other=[(d,alt,alt+T,8 if j else 0)]
                            def count(seg):
                                q,r,u=M.assemble_and_tag_bin_fast(ids,cats,seg,T,32,0);_,rt,valid=M.build_dense_targets(q[None],r[None],u[None],0);return np.count_nonzero(valid & ((rt==6)|(rt==7)))
                            assert y==(other if count(other)>count(x) else x);changed+=int(x!=y)
    assert changed;print('72 plan pairs passed; changed segment comparisons:',changed,flush=True)

def fit(data,out):
    sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest();assert sha(data/'train'/'offsets.npy')=='de4a8fbff88211bd47ebd9c76a7d8c538c80d3fc2b8b416d902116b3216adf4f';assert sha(data/'train'/'tokens.bin')=='f98683e160666018b8a76c16c938f0f6779366befbef8626cf9fbbbdc9898172';assert sha(data/'train'/'sessions.jsonl.gz')=='9127176e9c9760244cd73b9e60fd3096a35e2cc126df027c16ba9b0d550c0fde'
    counts=[0,0];base=M.choose_argument_window
    def observed(w,*args):
        v=base(w,*args);counts[0]+=1;counts[1]+=int(v!=w);return v
    M.choose_argument_window=observed; flags='--seed 4 --seq_len 256 --batch 2 --max_steps 3 --target_vocab 512 --tok_fit_docs 16 --tok_fit_slice_toks 1024 --layers 6 --hidden 64 --mlp_dim 96 --heads 4 --kv_heads 2 --head_dim 16 --rope_dim 16 --sliding_window 64 --d_rel 8 --rel_extent 64 --loop_end 3 --ctx_warmup 16 --ce_chunk 128 --mtp_cap 64 --compile 0 --preflight 0 --holdout_docs 4 --extra_enable 0 --log_every 1';sys.argv=[str(src/'train.py'),'--data',str(data),'--out',str(out),*flags.split()];M.main();summary=json.loads((out/'config.json').read_bytes());assert counts[1]>0;print('actual plan calls and nonstock choices',counts,flush=True);(out/'smoke_counts.json').write_text(json.dumps(counts))

if __name__=='__main__':
    if sys.argv[1]=='plans':plans()
    elif sys.argv[1]=='fit':fit(*(Path(v).resolve() for v in sys.argv[2:]))
    else:raise ValueError(sys.argv[1])
