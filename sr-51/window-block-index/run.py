"""Local implementation-only training comparison; builds all runtime data anew."""
import hashlib,json,os,shutil,subprocess,sys
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent;stock=here.parent/'inkling2-unloop24-args8-60m'/'recipe';picker=here.parent/'two-window-args'
sys.path[:0]=[str(here),str(picker)];from index import Index
from pick import choose
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()

def test():
    rng=np.random.default_rng(714);n=(1<<20)+517;x=rng.integers(0,9,n,dtype=np.uint16);c=rng.integers(0,9,n,dtype=np.uint8);c[:600]=6;x[255:259]=0
    mask=((c==6)|(c==7))&(x!=0);mask[0]=False;mask[1:] &= x[:-1]!=0;rank=np.r_[0,np.cumsum(mask)];idx=Index(c,x,0)
    for k in [*range(1025),*range((1<<20)-4,n+1),*rng.integers(n+1,size=5000)]:assert idx.rank(int(k))==rank[k]
    for T in (8,256,16384,32768):
        for _ in range(1000):
            length=int(rng.integers(T+1,4*T));lo=int(rng.integers(n-length));nw=1+(length-T+T//2-1)//(T//2);w=int(rng.integers(nw));args=(w,nw,lo,lo+length,T,int(rng.integers(1+T//4)));assert idx.choose(*args)==choose(*args,c,x,0)
    print('rank and 4000 window choices passed',flush=True)

def train(out,fixture):
    test();out.mkdir();src=out/'src';src.mkdir();dst=out/'fit';dst.mkdir()
    assert sha(fixture/'train'/'tokens.bin')=='f98683e160666018b8a76c16c938f0f6779366befbef8626cf9fbbbdc9898172'
    for f in stock.iterdir():
        if f.is_file():shutil.copyfile(f,src/f.name)
    for f in (here/'index.py',here/'bench.py',picker/'pick.py'):shutil.copyfile(f,src/f.name)
    subprocess.run(['git','apply','-p1',str(here.parent/'two-window-rep96'/'trainer.patch')],cwd=src,check=True);p=src/'train.py';assert sha(p)=='8c3963a6091267aa781b8ddfb842167df18e1b58b01ba17082951530a880105e';text=p.read_text()
    start=text.index('                from pick import choose');end=text.index('            if w == 0:',start);text=text[:start]+'                w = choice(w,n_win,slo,shi,T,warm)\n'+text[end:]
    for old,new in [('def pack_fn(T_stage: int, ep: int):','def raw_pack(T_stage, ep, mode, warmup, windows):'),('cw = min(int(args.ctx_warmup), T_stage // 4)','cw = min(warmup, T_stage // 4)'),('layer_windows=logical_windows, choice=(cats_mmap,toks,ctok.eos_id),','layer_windows=windows, choice=direct if mode is choose else mode,'),('        epoch_cache = {}','''        from pick import choose
        import bench
        def direct(*a):return choose(*a,cats_mmap,toks,ctok.eos_id)
        assert not meta_err and len(offs)==96
        idx=bench.measure(raw_pack,cats_mmap,toks,ctok.eos_id,args.out)
        def pack_fn(T,ep):
            actual=raw_pack(T,ep,idx.choose,args.ctx_warmup,logical_windows)
            bench.parity(actual,raw_pack(T,ep,choose,args.ctx_warmup,logical_windows))
            return actual
        epoch_cache = {}''')]:
        assert text.count(old)==1;text=text.replace(old,new)
    compile(text,str(p),'exec');p.write_text(text)
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',RAYON_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',TOKENIZERS_PARALLELISM='false',NANOTB_TRAIN_SECONDS='5400')
    flags='--seed 6 --seq_len 256 --batch 2 --max_steps 64 --target_vocab 8192 --tok_fit_docs 64 --tok_fit_slice_toks 4096 --layers 6 --hidden 48 --mlp_dim 64 --heads 3 --kv_heads 1 --head_dim 16 --sliding_window 64 --d_rel 8 --rel_extent 64 --loop_end 3 --prog_3stage 0 --ctx_warmup 16 --ce_chunk 128 --mtp_cap 64 --smem_ce 0 --compile 0 --preflight 0 --holdout_docs 4 --swa_k 0 --log_every 8 --step_wall_cap 5400'
    with (dst/'train.log').open('x') as f:subprocess.run([sys.executable,'-IB',str(p),'--data',str(fixture),'--out',str(dst),*flags.split()],stdout=f,stderr=subprocess.STDOUT,env=env,check=True)
    assert json.loads((dst/'config.json').read_text())['train_summary']['steps']==64;(out/'done').touch(exist_ok=False)

if __name__=='__main__':train(*(Path(v).resolve() for v in sys.argv[1:]))
