"""Exercise the submission's train/export/load path, using two CPU ranks. No GPU payload files are changed."""
import os
import sys
import tempfile
from pathlib import Path

for key in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','RAYON_NUM_THREADS'):
    os.environ[key] = '1'
os.environ['CUDA_VISIBLE_DEVICES'] = ''
os.environ['GLOO_SOCKET_IFNAME'] = 'lo'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
sys.path.insert(0, str(Path(__file__).resolve().parent/'recipe'))
import train
import model

def rank_main(rank, root):
    torch.set_num_threads(1)
    os.environ.update(WORLD_SIZE='2', RANK=str(rank), LOCAL_RANK=str(rank))
    init = dist.init_process_group
    def file_init(*args, **kwargs):
        return init(*args, **kwargs, init_method=(root/'rendezvous').as_uri(), world_size=2, rank=rank)
    dist.init_process_group = file_init
    sys.argv = ['train.py','--data',str(root),'--out',str(root/'out'),'--seed','17',
                '--hidden','64','--mlp_dim','192','--heads','4','--kv_heads','2','--head_dim','16',
                '--sliding_window','32','--rel_extent','64','--target_vocab','1024','--tok_fit_docs','24',
                '--batch','4','--seq_len','512','--max_steps','9','--log_every','1','--compile','0',
                '--swa_k','2','--warmup_steps','2']
    train._run_main()

if __name__ == '__main__':
    import gzip
    import itertools
    import json
    torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(prefix='sr47-blex-smoke-') as td:
        root=Path(td); split=root/'train'; split.mkdir(); (root/'out').mkdir(); (root/'tokenizer').symlink_to('/data/tokenizer')
        src=Path('/data/train'); tokens=np.memmap(src/'tokens.bin',mode='r',dtype=np.uint32)
        offsets=np.load(src/'offsets.npy')[:32]; chunks=[tokens[int(i):int(j)] for i,j in offsets]; lens=np.array([len(x) for x in chunks]); ends=lens.cumsum()
        np.concatenate(chunks).tofile(split/'tokens.bin'); np.save(split/'offsets.npy',np.stack([ends-lens,ends],axis=1))
        with gzip.open(src/'sessions.jsonl.gz','rb') as fin,gzip.open(split/'sessions.jsonl.gz','wb') as fout:
            fout.writelines(itertools.islice(fin,len(chunks)))
        mp.start_processes(rank_main,args=(root,),nprocs=2,start_method='fork')
        wrap=model.load(str(root/'out'),'cpu').eval(); assert wrap.model.num_ve==4
        clock=[json.loads(x) for x in (root/'out'/'clock.jsonl').read_text().splitlines()]; assert sum('step' in x and 'dt' in x for x in clock)==9
        text='{"path":"src/café.py","line":42}\n'; ids=wrap.tokenize(text); assert wrap.detokenize(ids)==text
        x=torch.tensor([ids*2]); z=wrap.logits(x); y=x.clone(); n=y.shape[1]//2; y[:,n:]=0
        assert torch.isfinite(z).all() and torch.equal(z,wrap.logits(x)) and torch.equal(z[:,:n],wrap.logits(y)[:,:n]); print('PASS: 2 ranks, 9 clocked steps, strict reload, four value projections, UTF-8 roundtrip, prefix and repeat logits.',flush=True)
