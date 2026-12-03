"""CPU-only transfer screen; use unchanged staged reference and selector sources."""
import gzip,hashlib,json,os,subprocess,sys
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parents[1];root=Path('/tmp/sr51-two-window-rep96-run');data=root/'data';panel=root/'panel.json';seeds=(8,9);arms=('control','selector')
sources={a:base/f'dataref-v1-{n}15'/'recipe' for a,n in zip(arms,('control','window'))}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_bytes())
def save(p,v):
    with p.open('x') as f:json.dump(v,f,allow_nan=False)

def prepare(out):
    assert sha(panel)=='d7c573bfdf2c666a0e1bc0530603b2a5db970959c591bbc37d425552b42d326b';p=load(panel);d=data/'train'
    assert [sha(d/n) for n in ('offsets.npy','sessions.jsonl.gz','tokens.bin')]==['de4a8fbff88211bd47ebd9c76a7d8c538c80d3fc2b8b416d902116b3216adf4f','9127176e9c9760244cd73b9e60fd3096a35e2cc126df027c16ba9b0d550c0fde','f98683e160666018b8a76c16c938f0f6779366befbef8626cf9fbbbdc9898172']
    with gzip.open(d/'sessions.jsonl.gz','rb') as f:keys=[json.loads(l)['repo_key'] for l in f]
    assert len(keys)==96 and len(set(p['repo_keys']))==len(p['ids'])==48 and not set(keys)&set(p['repo_keys']);assert not set(range(96))&set(p['ids']);hs=load(sources['control'].parent/'source-hashes.json');assert len(hs)==14
    for arm,src in sources.items():
        for n,h in hs.items():assert sha(src/n)==('bc30d3dd10d995a069f21eae9393502a5420524ab78d77451fddd7eaafe5070a' if arm=='selector' and n=='train.py' else h)
    out.mkdir();save(out/'panel.json',p)

def fit(out,s,a):
    dst=out/f'{s}-{a}';dst.mkdir();flags='--seq_len 256 --batch 2 --max_steps 128 --target_vocab 512 --tok_fit_docs 16 --tok_fit_slice_toks 1024 --layers 6 --hidden 64 --mlp_dim 96 --heads 4 --kv_heads 2 --head_dim 16 --rope_dim 16 --sliding_window 64 --d_rel 8 --rel_extent 64 --loop_end 3 --ctx_warmup 16 --ce_chunk 128 --mtp_cap 64 --compile 0 --preflight 0 --holdout_docs 4 --extra_enable 0 --log_every 16';cmd=[sys.executable,'-IB',str(sources[a]/'train.py'),'--data',str(data),'--out',str(dst),'--seed',str(s),*flags.split()]
    with (dst/'train.log').open('x') as f:subprocess.run(cmd,check=True,stdout=f,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',NANOTB_TRAIN_SECONDS='5400',TOKENIZERS_PARALLELISM='false',RAYON_NUM_THREADS='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1'))
    m,=load(dst/'config.json')['train_summary']['members'];assert m['steps']==128 and m['total_tokens']==65536;(dst/'done').touch(exist_ok=False)

def pair(out,s):
    sys.path[:0]=[str(sources['control']),'/task',str(base/'independent-bpe-d64-transfer')];import torch,bpe
    from nanotb import score,bpb
    torch.set_num_threads(1);ds=[out/f'{s}-{a}' for a in arms];assert all((p/'done').is_file() for p in ds) and sha(ds[0]/'custom_tok.json')==sha(ds[1]/'custom_tok.json');nets=[score.load_model(str(sources[a]),str(p),'cpu').eval() for a,p in zip(arms,ds)];assert all(n.context==256 for n in nets);offset=np.load('/data/train/offsets.npy');tokens=np.memmap('/data/train/tokens.bin',mode='r',dtype='uint32');dec=bpe.source_decoder();rng=np.random.default_rng(527);rows=[]
    with torch.inference_mode():
        for i in load(out/'panel.json')['ids']:
            text=bpe.held_text(tokens,offset[i],dec);net=nets[0];ids=np.array(net.tokenize(text),dtype=np.int64);assert net.detokenize(ids.tolist())==text;sp=score.tool_args_spans(text,score.tool_call_spans(text,score.assistant_spans(text)));nb=score.span_bytes(text,sp);pos=np.flatnonzero(score.model_output_mask(text,np.asarray(net.token_offsets(text),dtype=np.int64),sp));assert not np.any(pos==0);pick=np.sort(rng.choice(pos,min(16,len(pos)),replace=False));bits=np.zeros(2);count=0
            for lo,hi,st,_ in bpb.plan(len(ids),256,None,int(ids[0])):
                j=pick[(pick>=max(lo+1,st))&(pick<hi)]
                if len(j):
                    x=torch.from_numpy(ids[lo:j[-1]].copy())[None];k=torch.from_numpy(j-lo-1);y=torch.from_numpy(ids[j]);count+=len(j)
                    for h,model in enumerate(nets):bits[h]+=bpb._bits_of(model.logits(x)[0,k],y).sum()
            assert count==len(pick) and bool(count)==bool(nb);rows.append([nb,len(pos),count,*(bits*len(pos)/count if count else bits)])
    save(out/f'pair{s}.json',rows)

def report(out):
    rows=[np.array(load(out/f'pair{s}.json')) for s in seeds];n=rows[0][:,0];assert all(x.shape==(48,5) and np.array_equal(x[:,0],n) for x in rows);b=[x[:,3:].sum(0)/n.sum() for x in rows];ds=[x[:,4]-x[:,3] for x in rows];d=np.mean(ds,axis=0);ix=np.random.default_rng(52).integers(48,size=(10000,48));r=dict(seeds=[dict(seed=s,stock=c,selector=t,delta=t-c,wins=int((v<0).sum()),sampled=int(x[:,2].sum())) for s,(c,t),v,x in zip(seeds,b,ds,rows)],bytes=int(n.sum()),mean_delta=d.sum()/n.sum(),interval=np.quantile(d[ix].sum(1)/n[ix].sum(1),[.025,.975]).tolist(),passed=all(t<c for c,t in b));save(out/'result.json',r);print(json.dumps(r))

if __name__=='__main__':
    cmd=sys.argv[1];out=Path(sys.argv[2]).resolve()
    if cmd=='prepare':prepare(out)
    elif cmd=='fit':
        s=int(sys.argv[3]);a=sys.argv[4];assert s in seeds and a in arms;fit(out,s,a)
    elif cmd=='pair':
        s=int(sys.argv[3]);assert s in seeds;pair(out,s)
    elif cmd=='report':report(out)
    else:raise ValueError(cmd)
