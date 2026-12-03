"""Local TRAIN fixture and pinned checkpoints are external to the recipe."""
import ast,heapq,importlib.util,json,os,subprocess,sys
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here));from build import build,files,parent,sha
pins={'off':'8886a7fb50001b1ca14e62af1695abbd77dece135a3c45e67ad50f951e482cd2','on':'45298c469904d0959326414c9449591c569e3359bf91f134971cb0a5239cad5a'}
toksha='7fe040c902cc86fd1017f105bc04cffe6e242ac0fc61f7303424e579f6c145f1'

def prepare(out):
    out.mkdir();src=out/'src';build(src);assert all(sha(parent/n)==sha(src/n) for n in files if n!='train.py')
    def bins(src):
        env=dict(np=np,heapq=heapq);defs=[f for f in ast.parse(src.read_text()).body if getattr(f,'name','') in ('choose_args_window','build_eval_aligned_bins')];exec(compile(ast.Module(body=defs,type_ignores=[]),'bins','exec'),env);return env['build_eval_aligned_bins']
    a=bins(parent/'train.py');b=bins(src/'train.py');rng=np.random.default_rng(621);lens=np.array([0,32,64,65,110,128,137,289,41,17,65]);hi=np.cumsum(lens);off=np.stack((hi-lens,hi),axis=1);x=rng.integers(0,11,int(hi[-1]),dtype=np.uint16);r=rng.integers(0,9,len(x),dtype=np.uint8);hs=rng.integers(999999,size=len(hi));changed=0
    for ep in range(9):
        for one in (True,False):
            args=(off,64,None,one,hs,16,ep);u=a(*args);assert b(*args)==u;v=b(*args,choice=(r,x,0));changed+=int(u!=v);assert one or v==u
    assert changed>0;print('stock plan parity and treatment exposure verified',changed,flush=True)

def fit(out,arm,fixture,old):
    import torch
    assert arm in pins and sha(fixture/'train'/'offsets.npy')=='632209783d467a1c6ecf731bffddc2d3079c5ddd9975a4fd2797cb350fb25777';assert (fixture/'train'/'tokens.bin').samefile('/data/train/tokens.bin');ref=old/('2-control' if arm=='off' else '2-bridge');assert sha(ref/'model.pt')==pins[arm] and sha(ref/'custom_tok.json')==toksha
    src=out/'src';dst=out/arm;dst.mkdir();env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',RAYON_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',TOKENIZERS_PARALLELISM='false',NANOTB_TRAIN_SECONDS='5400')
    flags='--seed 2 --seq_len 256 --batch 2 --max_steps 128 --target_vocab 512 --tok_fit_docs 16 --tok_fit_slice_toks 1024 --layers 6 --hidden 48 --mlp_dim 64 --heads 3 --kv_heads 1 --head_dim 16 --sliding_window 64 --d_rel 8 --rel_extent 64 --loop_end 3 --prog_3stage 0 --stage3_double_batch 0 --ctx_warmup 16 --ce_chunk 128 --mtp_cap 64 --smem_ce 0 --compile 0 --preflight 0 --holdout_docs 4 --swa_k 0 --log_every 8 --step_wall_cap 5400'
    with (dst/'train.log').open('x') as f:subprocess.run([sys.executable,'-IB',str(src/'train.py'),'--data',str(fixture),'--out',str(dst),*flags.split(),*(['--two_window_args','1'] if arm=='on' else [])],check=True,env=env,stdout=f,stderr=subprocess.STDOUT)
    assert json.loads((dst/'config.json').read_text())['train_summary']['steps']==128 and sha(dst/'custom_tok.json')==toksha;torch.set_num_threads(1)
    def sd(d):return torch.load(d/'model.pt',weights_only=True,map_location='cpu')
    a,b=sd(ref),sd(dst);assert a.keys()==b.keys();mismatch=[k for k in a if not torch.equal(a[k],b[k])];assert not mismatch,mismatch
    sys.path.insert(0,str(src));spec=importlib.util.spec_from_file_location('private_integration_scorer',src/'model.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);net=m.load(str(dst),'cpu').eval();text='工具 A: café 🪟';ids=net.tokenize(text);assert net.detokenize(ids)==text and len(net.token_offsets(text))==len(ids);x=torch.tensor([ids]);y=net.logits(x);assert torch.isfinite(y).all();cut=len(ids)//2;y0=net.logits(x[:,:cut]);torch.testing.assert_close(y[:,:cut],y0,atol=1e-4,rtol=1e-4);assert torch.equal(y,net.logits(x));r=dict(arm=arm,matched_tensors=len(a),steps=128,tokenizer_sha=toksha,reload=True,probe_tokens=len(ids));(dst/'verified.json').write_text(json.dumps(r));print(r)

if __name__=='__main__':
    cmd=sys.argv[1];out=Path(sys.argv[2]).resolve()
    if cmd=='prepare':prepare(out)
    else:fit(out,cmd,*(Path(v).resolve() for v in sys.argv[3:]))
