"""Matched actual-trainer CPU experiment; not a timed submission."""
import gzip,hashlib,importlib.util,json,os,subprocess,sys
from pathlib import Path
import numpy as np
base=Path(__file__).resolve().parents[1];parent=base/'role-prior-bridge';stock=base/'inkling2-unloop24-args8-60m'/'recipe'
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(p,v):
    with p.open('x') as f:json.dump(v,f,indent=2,allow_nan=False)
def load(p):return json.loads(p.read_bytes())

def prepare(out,fixture,panel):
    assert sha(panel)=='8986f73a2c1e4774ec861be29c3b39ada16873765d54e359435db22b235729a1';p=load(panel);d=fixture/'train';o=d/'offsets.npy';assert sha(o)=='632209783d467a1c6ecf731bffddc2d3079c5ddd9975a4fd2797cb350fb25777';off=np.load(o);assert np.array_equal(off,np.load('/data/train/offsets.npy')[:len(off)]) and (d/'tokens.bin').samefile('/data/train/tokens.bin');assert not set(range(len(off)))&set(p['ids'])
    with gzip.open(d/'sessions.jsonl.gz','rb') as f:keys=[json.loads(l)['repo_key'] for l in f]
    assert len(keys)==len(off) and len(p['repo_keys'])==len(set(p['repo_keys']))==48 and not set(keys)&set(p['repo_keys']);assert sha(parent/'role_prior.py')=='8527fd85f3bb51de922d63088268226b587d6e78e29947291e4f73b9d29dda18';out.mkdir(exist_ok=False);subprocess.run([sys.executable,'-IB',str(parent/'build.py'),str(out/'src')],check=True);save(out/'panel.json',p);save(out/'fixture.json',str(fixture.resolve()))

def train(out,s,arm):
    assert s in (2,3) and arm in ('control','bridge');dst=out/f'{s}-{arm}';dst.mkdir();src=stock if arm=='control' else out/'src';env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',RAYON_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',TOKENIZERS_PARALLELISM='false',NANOTB_TRAIN_SECONDS='5400');flags='--seq_len 256 --batch 2 --max_steps 128 --target_vocab 512 --tok_fit_docs 16 --tok_fit_slice_toks 1024 --layers 6 --hidden 48 --mlp_dim 64 --heads 3 --kv_heads 1 --head_dim 16 --sliding_window 64 --d_rel 8 --rel_extent 64 --loop_end 3 --prog_3stage 0 --stage3_double_batch 0 --ctx_warmup 16 --ce_chunk 128 --mtp_cap 64 --smem_ce 0 --compile 0 --preflight 0 --holdout_docs 4 --swa_k 0 --log_every 8 --step_wall_cap 5400'
    with (dst/'train.log').open('x') as f:subprocess.run([sys.executable,'-IB',str(src/'train.py'),'--seed',str(s),'--data',load(out/'fixture.json'),'--out',str(dst),*flags.split()],env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    summary=load(dst/'config.json')['train_summary'];assert summary['steps']==128 and summary['total_tokens']==65536; (dst/'done').touch(exist_ok=False)

def pair(out,s):
    import torch
    sys.path[:0]=[str(stock),'/task',str(base/'independent-bpe-d64-transfer')];import bpe
    from nanotb import bpb,score
    torch.set_num_threads(1);sp=importlib.util.spec_from_file_location('private_role_eval',stock/'model.py');m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);paths=[out/f'{s}-{a}' for a in ('control','bridge')];assert all((p/'done').exists() for p in paths);assert sha(paths[0]/'custom_tok.json')==sha(paths[1]/'custom_tok.json');nets=[m.load(str(p),'cpu').eval() for p in paths];assert torch.equal(nets[0].model.marginal_bias,nets[1].model.marginal_bias) and nets[0].context==nets[1].context==256; rng=np.random.default_rng(527);data=np.memmap('/data/train/tokens.bin',mode='r',dtype=np.uint32);off=np.load('/data/train/offsets.npy');dec=bpe.source_decoder();panel=load(out/'panel.json');results=[]
    for i in panel['ids']:
        text=bpe.held_text(data,off[i],dec);tok=nets[0];doc=np.array(tok.tokenize(text),dtype=np.int64);assert tok.detokenize(doc.tolist())==text;spans=score.tool_args_spans(text,score.tool_call_spans(text,score.assistant_spans(text)));nb=score.span_bytes(text,spans);pos=np.flatnonzero(score.model_output_mask(text,np.asarray(tok.token_offsets(text),dtype=np.int64),spans));assert not np.any(pos==0);sel=np.sort(rng.choice(pos,min(32,len(pos)),replace=False));bits=np.zeros(2);n=0
        for lo,hi,st,_ in bpb.plan(len(doc),256,None,int(doc[0])):
            j=sel[(sel>=max(lo+1,st))&(sel<hi)];
            if len(j):
                x=torch.from_numpy(doc[lo:j[-1]].copy())[None];idx=torch.from_numpy(j-lo-1);y=torch.from_numpy(doc[j]);n+=len(j)
                for k,net in enumerate(nets):bits[k]+=bpb._bits_of(net.logits(x)[0,idx],y).sum()
        assert n==len(sel) and (n>0)==(nb>0);results.append([nb,len(pos),n,*(bits*len(pos)/n if n else bits)])
    save(out/f'pair{s}.json',results)

def report(out):
    x,y=[np.array(load(out/f'pair{s}.json')) for s in (2,3)];assert np.array_equal(x[:,0],y[:,0]) and len(x)==len(y)==48;nb=x[:,0];results=[];diff=[]
    for s,r in [(2,x),(3,y)]:
        c,t=r[:,3:].sum(0)/nb.sum();d=r[:,4]-r[:,3];diff.append(d);results.append(dict(seed=s,control=c,bridge=t,delta=t-c,wins=int((d<0).sum()),sampled=int(r[:,2].sum())))
    ix=np.random.default_rng(52).integers(len(nb),size=(10000,len(nb)));d=np.mean(diff,axis=0);ci=np.quantile(d[ix].sum(1)/nb[ix].sum(1),[.025,.975]);r=dict(seeds=results,mean_delta=d.sum()/nb.sum(),interval=ci.tolist(),bytes=int(nb.sum()),passed=all(v['delta']<0 for v in results));save(out/'result.json',r);print(json.dumps(r,indent=2))

if __name__=='__main__':
    cmd=sys.argv[1];out=Path(sys.argv[2]);
    if cmd=='prepare':prepare(out,*map(Path,sys.argv[3:5]))
    elif cmd=='train':train(out,int(sys.argv[3]),sys.argv[4])
    elif cmd=='pair':pair(out,int(sys.argv[3]))
    elif cmd=='report':report(out)
    else:raise ValueError(cmd)
