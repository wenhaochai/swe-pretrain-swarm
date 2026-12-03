"""CPU replication only. Scratch artifacts are not submission inputs."""
import gzip,json,os,shutil,subprocess,sys
from itertools import islice
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'role-prior-quality'))
import quality as Q
seeds=(4,5)
assert Q.sha(Path(Q.__file__))=='c09470ddbbf540ef77bf2d6034f8b94ab30422307f2e2d994590f12063d899ed'

def prepare(out,panel):
    assert Q.sha(panel)=='8986f73a2c1e4774ec861be29c3b39ada16873765d54e359435db22b235729a1'
    p=Q.load(panel);assert len(set(p['repo_keys']))==len(p['ids'])==48 and not set(range(96))&set(p['ids'])
    root=Path('/data');out.mkdir();fixture=out/'data';d=fixture/'train';d.mkdir(parents=True);(fixture/'tokenizer').mkdir();(fixture/'tokenizer'/'tokenizer.json').symlink_to(root/'tokenizer'/'tokenizer.json')
    keys=[]
    with gzip.open(root/'train'/'sessions.jsonl.gz','rb') as f,gzip.open(d/'sessions.jsonl.gz','xb') as g:
        for line in islice(f,96):keys.append(json.loads(line)['repo_key']);g.write(line)
    assert len(keys)==96 and not set(keys)&set(p['repo_keys'])
    off=np.load(root/'train'/'offsets.npy')[:96];assert off[0,0]==0 and np.array_equal(off[1:,0],off[:-1,1]);np.save(d/'offsets.npy',off)
    with (root/'train'/'tokens.bin').open('rb') as f:data=f.read(int(off[-1,1])*4)
    assert len(data)==int(off[-1,1])*4;(d/'tokens.bin').write_bytes(data)
    src=out/'src';src.mkdir();select=here.parent/'two-window-args'/'pick.py';assert Q.sha(select)=='dd8502c08e115b02e023d966a80b8b70b0c15ee35daa3ec8f320a32b440aa69d'
    for f in Q.stock.iterdir():
        if f.is_file():shutil.copyfile(f,src/f.name)
    shutil.copyfile(select,src/'pick.py');subprocess.run(['git','apply','-p1',str(here/'trainer.patch')],cwd=src,check=True);assert Q.sha(src/'train.py')=='8c3963a6091267aa781b8ddfb842167df18e1b58b01ba17082951530a880105e'
    Q.save(out/'fixture.json',str(fixture.resolve()));Q.save(out/'panel.json',p);(out/'verified').touch()

def train(out,s,arm):
    assert s in seeds and arm in ('control','bridge');dst=out/f'{s}-{arm}';dst.mkdir();src=Q.stock if arm=='control' else out/'src'
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',RAYON_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',TOKENIZERS_PARALLELISM='false',NANOTB_TRAIN_SECONDS='5400')
    flags='--seq_len 256 --batch 2 --max_steps 256 --target_vocab 512 --tok_fit_docs 16 --tok_fit_slice_toks 1024 --layers 6 --hidden 48 --mlp_dim 64 --heads 3 --kv_heads 1 --head_dim 16 --sliding_window 64 --d_rel 8 --rel_extent 64 --loop_end 3 --prog_3stage 0 --stage3_double_batch 0 --ctx_warmup 16 --ce_chunk 128 --mtp_cap 64 --smem_ce 0 --compile 0 --preflight 0 --holdout_docs 4 --swa_k 0 --log_every 8 --step_wall_cap 5400'
    with (dst/'train.log').open('x') as f:subprocess.run([sys.executable,'-IB',str(src/'train.py'),'--seed',str(s),'--data',Q.load(out/'fixture.json'),'--out',str(dst),*flags.split()],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    r=Q.load(dst/'config.json')['train_summary'];assert r['steps']==256 and r['total_tokens']==131072;(dst/'done').touch(exist_ok=False)

def report(out):
    rows=[np.array(Q.load(out/f'pair{s}.json')) for s in seeds];nb=rows[0][:,0];assert all(x.shape==(48,5) and np.array_equal(x[:,0],nb) for x in rows);ds=[];results=[]
    for s,x in zip(seeds,rows):
        c,t=x[:,3:].sum(0)/nb.sum();d=x[:,4]-x[:,3];ds.append(d);results.append(dict(seed=s,control=c,two_choice=t,delta=t-c,wins=int((d<0).sum()),sampled=int(x[:,2].sum())))
    ix=np.random.default_rng(52).integers(48,size=(10000,48));d=np.mean(ds,axis=0);r=dict(seeds=results,bytes=int(nb.sum()),mean_delta=d.sum()/nb.sum(),interval=np.quantile(d[ix].sum(1)/nb[ix].sum(1),[.025,.975]).tolist(),passed=all(v['delta']<0 for v in results));Q.save(out/'result.json',r);print(json.dumps(r,indent=2))

if __name__=='__main__':
    cmd=sys.argv[1];out=Path(sys.argv[2]).resolve()
    if cmd=='prepare':prepare(out,Path(sys.argv[3]))
    else:
        assert (out/'verified').is_file()
        if cmd=='train':train(out,int(sys.argv[3]),sys.argv[4])
        elif cmd=='pair':Q.pair(out,int(sys.argv[3]))
        elif cmd=='report':report(out)
        else:raise ValueError(cmd)
