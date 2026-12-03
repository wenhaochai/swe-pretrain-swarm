"""CPU-only implementation comparison, identical fit settings to parent."""
import hashlib,json,os,shutil,subprocess,sys
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent;stock=here.parent/'inkling2-unloop24-args8-60m'/'recipe';picker=here.parent/'two-window-args'
sys.path[:0]=[str(here),str(picker)];from scan import Scan
from pick import choose
sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()

def test():
    from concurrent.futures import ThreadPoolExecutor
    rng=np.random.default_rng(919);x=rng.integers(0,32,150000,dtype=np.uint16);c=rng.integers(0,10,len(x),dtype=np.uint8);x[300:309]=0;c[:64]=0;s=Scan(c,x,0);cases=[]
    for T in (16,256,16384,32768):
        for _ in range(250):
            n=int(rng.integers(T+1,4*T));lo=int(rng.integers(len(x)-n));nw=1+(n-T+T//2-1)//(T//2);cases.append((int(rng.integers(nw)),nw,lo,lo+n,T,int(rng.integers(1+T//4))))
    cases.extend([(0,2,0,17,16,0),(1,2,0,17,16,4)])
    with ThreadPoolExecutor(max_workers=2) as ex:got=list(ex.map(lambda a:s.choose(*a),cases))
    assert got==[choose(*a,c,x,0) for a in cases];print('1002 threaded choices matched',flush=True)

def run(out,fixture):
    test();out.mkdir();src=out/'src';src.mkdir();dst=out/'fit';dst.mkdir()
    assert sha(fixture/'train'/'tokens.bin')=='f98683e160666018b8a76c16c938f0f6779366befbef8626cf9fbbbdc9898172' and sha(fixture/'train'/'offsets.npy')=='de4a8fbff88211bd47ebd9c76a7d8c538c80d3fc2b8b416d902116b3216adf4f'
    for f in stock.iterdir():
        if f.is_file():shutil.copyfile(f,src/f.name)
    for f in (here/'bench.py',here/'scan.py',picker/'pick.py'):shutil.copyfile(f,src/f.name)
    subprocess.run(['git','apply','-p1',str(here/'parity-trainer.patch')],cwd=src,check=True);assert sha(src/'train.py')=='cc6f3e8d40ed84dee394601c5b3adaff752ea468221c651a07d535bd6da5ce4b'
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',RAYON_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',TOKENIZERS_PARALLELISM='false',NANOTB_TRAIN_SECONDS='5400')
    flags='--seed 6 --seq_len 256 --batch 2 --max_steps 64 --target_vocab 8192 --tok_fit_docs 64 --tok_fit_slice_toks 4096 --layers 6 --hidden 48 --mlp_dim 64 --heads 3 --kv_heads 1 --head_dim 16 --sliding_window 64 --d_rel 8 --rel_extent 64 --loop_end 3 --prog_3stage 0 --ctx_warmup 16 --ce_chunk 128 --mtp_cap 64 --smem_ce 0 --compile 0 --preflight 0 --holdout_docs 4 --swa_k 0 --log_every 8 --step_wall_cap 5400'
    with (dst/'train.log').open('x') as f:subprocess.run([sys.executable,'-IB',str(src/'train.py'),'--data',str(fixture),'--out',str(dst),*flags.split()],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    assert json.loads((dst/'config.json').read_text())['train_summary']['steps']==64
    trials=json.loads((dst/'scan-timing.json').read_text());med={}
    for m in ('direct','view','scratch'):
        times=[r['total_ms'] for r in trials if r['mode']==m];assert len(times)==6;med[m]=np.median(times,axis=0)
    winner='direct'
    for m in ('view','scratch'):
        if np.all(med[m]<med[winner]):winner=m
    result=dict(medians={k:v.tolist() for k,v in med.items()},winner=winner);(out/'result.json').write_text(json.dumps(result,indent=2));print(result)

if __name__=='__main__':run(*(Path(v).resolve() for v in sys.argv[1:]))
