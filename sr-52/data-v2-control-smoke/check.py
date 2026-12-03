"""Exercise the exact staged files on a reduced-width distributed synthetic dataset."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import socket
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory

import numpy as np
import torch

recipe=Path(__file__).resolve().parents[1]/'data-v2-control15/recipe'
sys.path.insert(0,str(recipe))
import train as tr
from nanotb import judge, score


def main(root,archive):
    digest=hashlib.sha256(archive.read_bytes()).hexdigest()
    assert digest==json.loads((recipe.parent/'attempt.json').read_text())['submission_sha256']
    with tarfile.open(archive) as f:
        names=f.getnames(); assert len(names)==14 and set(names)=={p.name for p in recipe.iterdir() if p.is_file()}
        for name in names: assert f.extractfile(name).read()==(recipe/name).read_bytes()
    judge.check_submission(str(recipe)); assert judge.read_speedrun_budget(str(recipe))==(900,True)
    train=root/'train'; train.mkdir(); td=root/'tokenizer'; td.mkdir()
    sp={s:i+256 for i,s in enumerate(tr.CANONICAL_SPECIALS)}
    (td/'tokenizer.json').write_text(json.dumps({'model':{'vocab':tr._bytes_to_unicode()},'added_tokens':[{'id':i,'content':s} for s,i in sp.items()]}))
    enc=tr.M.CopyTikTok(tr.M.COPY_BPE_PAT,{bytes([i]):i for i in range(256)},sp,256+len(sp),256,257)
    rng=np.random.default_rng(5208)
    def text(n):
        word=''.join(rng.choice(list('abcdefghijklmnopqrstuvwxyz'),n))
        return '<|start_header_id|>assistant<|end_header_id|>\n<tool_call>\n{"name": "toy", "arguments": {"x":"'+word+'"}}\n</tool_call><|eot_id|>'
    offsets=[0]
    with gzip.open(train/'sessions.jsonl.gz','wt') as f,(train/'tokens.bin').open('wb') as binfile:
        for i in range(96):
            t=text(200+i%19); ids=np.asarray([enc.bos_id,*enc.encode(t),enc.eos_id],np.uint32); ids.tofile(binfile); offsets.append(offsets[-1]+len(ids));print(json.dumps(dict(id=str(i),repo_key=f'toy{i//6}',instance_id=f'pair{i//3}',resolved=int(i//3%2),text=t)),file=f)
    np.save(train/'offsets.npy',np.column_stack((offsets[:-1],offsets[1:])))
    out=root/'out'; env=dict(os.environ,CUDA_VISIBLE_DEVICES='',GLOO_SOCKET_IFNAME='lo',NANOTB_MODE='speedrun',NANOTB_BUDGET_SECONDS='900')
    with socket.socket() as sock:
        sock.bind(('127.0.0.1',0));port=sock.getsockname()[1]
    subprocess.run([sys.executable,'-I','-m','torch.distributed.run','--nproc-per-node=2','--master-addr=127.0.0.1',f'--master-port={port}',str(recipe/'train.py'),'--data',str(root),'--out',str(out),'--batch','2','--hidden','32','--mlp_dim','64','--heads','4','--kv_heads','2','--head_dim','8','--rope_dim','8','--d_rel','4','--rel_extent','32','--sliding_window','32','--seq_len','128','--target_vocab','512','--tok_fit_docs','8','--max_steps','2','--compile','0'],env=env,check=True,timeout=360)
    cfg=json.loads((out/'config.json').read_text()); stats=cfg['train_summary']; sel=stats['selection']; m=stats['members'][0];assert cfg['model']['layers']==12 and cfg['model']['loop_num_passes']==1 and m['steps']==2 and all(sel[k] for k in ('use_inst','use_repo','use_res'))
    probe=root/'probe.jsonl';probe.write_text(json.dumps(dict(id='fresh',text=text(95))))
    result=score.aggregate([score.worker(str(recipe),str(out),str(probe),0,1,None,device=torch.device('cpu'),stateless=True)],0,1.)
    checks={k:bool(result[k]) for k in ('causal_check','stateless_check','roundtrip_check','offsets_check')};assert all(checks.values()) and result['bytes_tool_args']==103
    print('SMOKE '+json.dumps(dict(digest=digest,layers=cfg['model']['layers'],passes=cfg['model']['loop_num_passes'],steps=m['steps'],tokens=m['total_tokens'],selection=sel,checks=checks,arg_bytes=result['bytes_tool_args'],train_wall=stats['wall_s'])),flush=True)


if __name__=='__main__':
    with TemporaryDirectory() as tmp:main(Path(tmp),Path(sys.argv[1]))
