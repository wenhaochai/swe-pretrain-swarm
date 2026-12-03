"""External harness, never packed. One marker after each real train.main returns."""
import hashlib,importlib.util,json,os,sys
from pathlib import Path
out=Path(sys.argv[1]).resolve();data=Path(sys.argv[2]).resolve();src=out/'recipe';manifest=json.loads((out/'manifest.json').read_bytes());sha=lambda p:hashlib.sha256(p.read_bytes()).hexdigest()
assert all(sha(src/n)==h for n,h in manifest['files'].items());assert sha(out/'window-view-60m.tar.gz')==manifest['archive'];assert sha(data/'train'/'offsets.npy')=='632209783d467a1c6ecf731bffddc2d3079c5ddd9975a4fd2797cb350fb25777' and (data/'train'/'tokens.bin').samefile('/data/train/tokens.bin')
sys.path[:0]=[str(src),'/task'];import train,torch
rank=int(os.environ['RANK']);assert int(os.environ['WORLD_SIZE'])==8 and not torch.cuda.is_available();dst=out/'fit';flags='--seed 2 --seq_len 256 --batch 8 --max_steps 3 --target_vocab 512 --tok_fit_docs 16 --tok_fit_slice_toks 1024 --layers 6 --hidden 48 --mlp_dim 64 --heads 3 --kv_heads 1 --head_dim 16 --sliding_window 64 --d_rel 8 --rel_extent 64 --loop_end 3 --prog_3stage 0 --ctx_warmup 16 --ce_chunk 128 --mtp_cap 64 --smem_ce 0 --compile 0 --preflight 0 --holdout_docs 4 --swa_k 1 --log_every 1 --step_wall_cap 900'
sys.argv=[str(src/'train.py'),'--data',str(data),'--out',str(dst),*flags.split()];train.guard_dev_opens(str(data));assert train.parse().two_window_args==1
# Observe actual selector calls on every rank, delegating every decision to the unmodified function.
choose=train.choose_args_window;counts=[0,0]
def observed(w,*args):
    v=choose(w,*args);counts[0]+=1;counts[1]+=int(v!=w);return v
train.choose_args_window=observed;train.main();assert counts[1]>0 and not torch.distributed.is_initialized()
with (out/f'rank{rank}.json').open('x') as f:json.dump(dict(rank=rank,calls=counts[0],changed=counts[1],destroyed=True),f)
