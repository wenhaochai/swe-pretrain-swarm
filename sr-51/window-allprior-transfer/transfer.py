"""TRAIN-only matched prior-by-window transfer experiment; no submission artifact."""
import gzip,json,os,subprocess,sys
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parent/'two-window-rep96'));import replicate as R
Q=R.Q
assert Q.sha(Path(R.__file__))=='4c138fdc46896c3345561e9bda1fe3e840d5bd9a1b8e2437041ec38dd0bbe5f2'
score_pins={4:'afa8140bc2794c930545d99e9383839b177875614976a703d5e6616204a32785',5:'4aae54aa38e67a5e287b30aa188101936f9b6e722d86946de5ce2707dce46098'}
model_pins={4:'aba2486223a12ce990e82b9af0c40b3297d370e39914445081eb12d5deae8d6a',5:'60d25b9b17f3c8f7ecfbc1a58354c93c0a37eb217631b91c766868f9130e9667'}
tok_pins={4:'9117db660fca6a50d7bb6ae331c124bd201f8283e41c49eb85032a2009f7b10c',5:'39d2ac456013d20e5020a2e23354bdf08ac7a730f5085c65b4285758028700d9'}

def prepare(out,prior):
    out.mkdir();panel=prior/'panel.json';assert Q.sha(panel)=='d7c573bfdf2c666a0e1bc0530603b2a5db970959c591bbc37d425552b42d326b';p=Q.load(panel);fixture=prior/'data';d=fixture/'train'
    assert [Q.sha(d/n) for n in ('offsets.npy','sessions.jsonl.gz','tokens.bin')]==['de4a8fbff88211bd47ebd9c76a7d8c538c80d3fc2b8b416d902116b3216adf4f','9127176e9c9760244cd73b9e60fd3096a35e2cc126df027c16ba9b0d550c0fde','f98683e160666018b8a76c16c938f0f6779366befbef8626cf9fbbbdc9898172']
    with gzip.open(d/'sessions.jsonl.gz','rb') as f:keys=[json.loads(l)['repo_key'] for l in f]
    assert len(keys)==96 and len(set(p['repo_keys']))==48 and not set(keys)&set(p['repo_keys']);assert not set(range(96))&set(p['ids'])
    for s in R.seeds:assert Q.sha(prior/f'pair{s}.json')==score_pins[s] and Q.sha(prior/f'{s}-control'/'model.pt')==model_pins[s]
    Q.save(out/'fixture.json',str(fixture));Q.save(out/'panel.json',p);Q.save(out/'prior.json',str(prior));subprocess.run([sys.executable,'-IB',str(here.parent/'window-view-integration'/'build.py'),str(out/'src')],check=True);assert Q.sha(out/'src'/'train.py')=='fbeed2c5f4c9cabc948c57335512ba9465505fcec9c0985e74b6a35fb8fafc0b'

def fit(out,s,arm):
    assert s in R.seeds and arm in ('control','bridge');dst=out/f'{s}-{arm}';dst.mkdir();flags='--head_prior all --seq_len 256 --batch 2 --max_steps 256 --target_vocab 512 --tok_fit_docs 16 --tok_fit_slice_toks 1024 --layers 6 --hidden 48 --mlp_dim 64 --heads 3 --kv_heads 1 --head_dim 16 --sliding_window 64 --d_rel 8 --rel_extent 64 --loop_end 3 --prog_3stage 0 --stage3_double_batch 0 --ctx_warmup 16 --ce_chunk 128 --mtp_cap 64 --smem_ce 0 --compile 0 --preflight 0 --holdout_docs 4 --swa_k 0 --log_every 8 --step_wall_cap 5400'
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',RAYON_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',TOKENIZERS_PARALLELISM='false',NANOTB_TRAIN_SECONDS='5400');cmd=[sys.executable,'-IB',str(out/'src'/'train.py'),'--data',Q.load(out/'fixture.json'),'--out',str(dst),'--seed',str(s),'--two_window_args',str(int(arm=='bridge')),*flags.split()]
    with (dst/'train.log').open('x') as f:subprocess.run(cmd,env=env,check=True,stdout=f,stderr=subprocess.STDOUT)
    res=Q.load(dst/'config.json')['train_summary'];assert res['steps']==256 and res['total_tokens']==131072 and Q.sha(dst/'custom_tok.json')==tok_pins[s];(dst/'done').touch(exist_ok=False)

def paired(out,s):
    import torch
    old=Path(Q.load(out/'prior.json'));a=torch.load(old/f'{s}-control'/'model.pt',map_location='cpu',weights_only=True)['marginal_bias'];b=torch.load(out/f'{s}-control'/'model.pt',map_location='cpu',weights_only=True)['marginal_bias'];assert not torch.equal(a,b)
    Q.pair(out,s);assert np.array_equal(np.asarray(Q.load(out/f'pair{s}.json'))[:,:3],np.asarray(Q.load(old/f'pair{s}.json'))[:,:3]);(out/f'matched{s}').touch(exist_ok=False)

def report(out):
    old=Path(Q.load(out/'prior.json'));assert all((out/f'matched{s}').exists() and Q.sha(old/f'pair{s}.json')==score_pins[s] for s in R.seeds);R.report(out);diff=[];per=[]
    for s in R.seeds:
        a=np.array(Q.load(out/f'pair{s}.json'));b=np.array(Q.load(old/f'pair{s}.json'));nb=a[:,0];d=(a[:,4]-a[:,3])-(b[:,4]-b[:,3]);diff.append(d);per.append(float(d.sum()/nb.sum()))
    ix=np.random.default_rng(52).integers(48,size=(10000,48));d=np.mean(diff,axis=0);r=dict(all_minus_args8_window_delta=per,mean=float(d.sum()/nb.sum()),interval=np.quantile(d[ix].sum(1)/nb[ix].sum(1),[.025,.975]).tolist());Q.save(out/'interaction.json',r);print(json.dumps(r))

if __name__=='__main__':
    cmd=sys.argv[1];out=Path(sys.argv[2]).resolve()
    if cmd=='prepare':prepare(out,Path(sys.argv[3]).resolve())
    elif cmd=='work':
        s=int(sys.argv[3]);fit(out,s,'control');fit(out,s,'bridge');paired(out,s)
    elif cmd=='report':report(out)
    else:raise ValueError(cmd)
