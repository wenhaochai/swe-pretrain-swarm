"""Matched T512/B1 selector transfer with fixed tokens per optimizer update."""
import importlib.util,os,subprocess,sys
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parent/'window-allprior-transfer'));import transfer as P
Q=P.Q;R=P.R;base=Q.base;stock=Q.stock;sha=Q.sha;load=Q.load;save=Q.save
assert sha(Path(P.__file__))=='62022a18a2d87faf9835109958219c7ee70d41c4877bae46e9e9ff36d1b723ce'

def fit(out,s,arm):
    assert s in R.seeds and arm in ('control','bridge');dst=out/f'{s}-{arm}';dst.mkdir();flags='--head_prior args8 --seq_len 512 --batch 1 --max_steps 256 --target_vocab 512 --tok_fit_docs 16 --tok_fit_slice_toks 1024 --layers 6 --hidden 48 --mlp_dim 64 --heads 3 --kv_heads 1 --head_dim 16 --sliding_window 64 --d_rel 8 --rel_extent 64 --loop_end 3 --prog_3stage 0 --stage3_double_batch 0 --ctx_warmup 16 --ce_chunk 128 --mtp_cap 64 --smem_ce 0 --compile 0 --preflight 0 --holdout_docs 4 --swa_k 0 --log_every 8 --step_wall_cap 5400'
    env=dict(os.environ,OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',RAYON_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',TOKENIZERS_PARALLELISM='false',NANOTB_TRAIN_SECONDS='5400');cmd=[sys.executable,'-IB',str(out/'src'/'train.py'),'--data',Q.load(out/'fixture.json'),'--out',str(dst),'--seed',str(s),'--two_window_args',str(int(arm=='bridge')),*flags.split()]
    with (dst/'train.log').open('x') as f:subprocess.run(cmd,env=env,check=True,stdout=f,stderr=subprocess.STDOUT)
    res=Q.load(dst/'config.json')['train_summary'];assert res['steps']==256 and res['total_tokens']==131072 and Q.sha(dst/'custom_tok.json')==P.tok_pins[s];(dst/'done').touch(exist_ok=False)

def pair(out,s):
    import torch
    sys.path[:0]=[str(stock),'/task',str(base/'independent-bpe-d64-transfer')];import bpe
    from nanotb import bpb,score
    torch.set_num_threads(1);sp=importlib.util.spec_from_file_location('private_role_eval',stock/'model.py');m=importlib.util.module_from_spec(sp);sp.loader.exec_module(m);paths=[out/f'{s}-{a}' for a in ('control','bridge')];assert all((p/'done').exists() for p in paths);assert sha(paths[0]/'custom_tok.json')==sha(paths[1]/'custom_tok.json');nets=[m.load(str(p),'cpu').eval() for p in paths];assert torch.equal(nets[0].model.marginal_bias,nets[1].model.marginal_bias) and nets[0].context==nets[1].context==512; rng=np.random.default_rng(527);data=np.memmap('/data/train/tokens.bin',mode='r',dtype=np.uint32);off=np.load('/data/train/offsets.npy');dec=bpe.source_decoder();panel=load(out/'panel.json');results=[]
    for i in panel['ids']:
        text=bpe.held_text(data,off[i],dec);tok=nets[0];doc=np.array(tok.tokenize(text),dtype=np.int64);assert tok.detokenize(doc.tolist())==text;spans=score.tool_args_spans(text,score.tool_call_spans(text,score.assistant_spans(text)));nb=score.span_bytes(text,spans);pos=np.flatnonzero(score.model_output_mask(text,np.asarray(tok.token_offsets(text),dtype=np.int64),spans));assert not np.any(pos==0);sel=np.sort(rng.choice(pos,min(32,len(pos)),replace=False));bits=np.zeros(2);n=0
        for lo,hi,st,_ in bpb.plan(len(doc),512,None,int(doc[0])):
            j=sel[(sel>=max(lo+1,st))&(sel<hi)];
            if len(j):
                x=torch.from_numpy(doc[lo:j[-1]].copy())[None];idx=torch.from_numpy(j-lo-1);y=torch.from_numpy(doc[j]);n+=len(j)
                for k,net in enumerate(nets):bits[k]+=bpb._bits_of(net.logits(x)[0,idx],y).sum()
        assert n==len(sel) and (n>0)==(nb>0);results.append([nb,len(pos),n,*(bits*len(pos)/n if n else bits)])
    save(out/f'pair{s}.json',results)

if __name__=='__main__':
    cmd=sys.argv[1];out=Path(sys.argv[2]).resolve()
    if cmd=='prepare':P.prepare(out,Path(sys.argv[3]).resolve())
    elif cmd=='work':
        s=int(sys.argv[3]);fit(out,s,'control');fit(out,s,'bridge');pair(out,s);prior=Path(load(out/'prior.json'));assert np.array_equal(np.asarray(load(out/f'pair{s}.json'))[:,:3],np.asarray(load(prior/f'pair{s}.json'))[:,:3]);(out/f'matched{s}').touch(exist_ok=False)
    elif cmd=='report':
        assert all((out/f'matched{s}').exists() for s in R.seeds);R.report(out)
    else:raise ValueError(cmd)
