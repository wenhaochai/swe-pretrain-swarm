"""Reduced CPU integration check, never included in control15.tar.gz."""
import hashlib,json,os,subprocess,sys
from pathlib import Path
root=Path(__file__).resolve().parent;src=root/'recipe';out=Path(sys.argv[1]);out.mkdir();data=Path('/tmp/sr51-two-window-rep96-run/data');sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
for n,h in json.loads((root/'source-hashes.json').read_bytes()).items():assert sha(src/n)==h
assert sha(data/'train'/'tokens.bin')=='f98683e160666018b8a76c16c938f0f6779366befbef8626cf9fbbbdc9898172'
flags='--seed 8 --seq_len 256 --batch 2 --max_steps 3 --target_vocab 512 --tok_fit_docs 16 --tok_fit_slice_toks 1024 --layers 6 --hidden 64 --mlp_dim 96 --heads 4 --kv_heads 2 --head_dim 16 --rope_dim 16 --sliding_window 64 --d_rel 8 --rel_extent 64 --loop_end 3 --ctx_warmup 16 --ce_chunk 128 --mtp_cap 64 --compile 0 --preflight 0 --holdout_docs 4 --extra_enable 0';os.environ.update(CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',RAYON_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',NANOTB_TRAIN_SECONDS='900')
with (out/'train.log').open('x') as f:subprocess.run([sys.executable,'-IB',str(src/'train.py'),'--data',str(data),'--out',str(out),*flags.split()],stdout=f,stderr=subprocess.STDOUT,check=True)
m,=json.loads((out/'config.json').read_bytes())['train_summary']['members'];assert (m['steps'],m['total_tokens'])==(3,1536)
sys.path[:0]=[str(src),'/task'];import torch
from nanotb import score
torch.set_num_threads(1);net=score.load_model(str(src),str(out),'cpu').eval();text='edit: {"argument":"λ雪"}\n';ids=net.tokenize(text);assert net.detokenize(list(ids))==text;x=torch.tensor(list(ids))[None];k=x.shape[1]//2;assert k>0
with torch.inference_mode():
    z=net.logits(x).clone();again=net.logits(x);prefix=net.logits(x[:,:k]);assert torch.isfinite(z).all() and torch.equal(z,again);torch.testing.assert_close(prefix,z[:,:k],atol=1e-4,rtol=1e-4)
print('CPU smoke passed:',m['steps'],'updates,',m['total_tokens'],'training tokens,',x.shape[1],'probe tokens',flush=True)
