"""Usage: python -I -B check_smoke.py RECIPE NEW_RUN_DIR. Train rows only, no dev mount inside."""
import gzip
import itertools
import json
import math
import os
from pathlib import Path
import re
import socket
import subprocess
import sys

WORLD=int(os.environ.get("GAIN_SMOKE_RANKS", "2"))
assert WORLD in (2,8)
FLAGS='''--max_steps 6 --seq_len 512 --batch 2 --hidden 32 --mlp_dim 96 --heads 4 --kv_heads 1 --head_dim 8 --d_rel 4 --sliding_window 32 --rel_extent 32 --target_vocab 1024 --tok_fit_docs 24 --tok_fit_slice_toks 512 --warmup_steps 2 --swa_every 2 --pema_every 2 --val_docs 2 --seen_eval_docs 1 --compile 0 --log_every 1'''.split()


if WORLD == 8:
    # Teardown-only profile: actual trainer, no eight-rank CPU fit.
    for flag,value in (("--max_steps","2"),("--seq_len","32"),("--batch","8")):
        FLAGS[FLAGS.index(flag)+1]=value


def launch(recipe, out):
    import numpy as np
    out.mkdir(); src=Path('/data/train'); train=out/'data/train'; train.mkdir(parents=True)
    offsets=np.load(src/'offsets.npy',mmap_mode='r',allow_pickle=False)[:24]; assert offsets.shape==(24,2)
    np.save(train/'offsets.npy',offsets); sz=4*int(offsets[-1,1]);
    with (src/'tokens.bin').open('rb') as f: buf=f.read(sz)
    assert len(buf)==sz; (train/'tokens.bin').write_bytes(buf)
    with gzip.open(src/'sessions.jsonl.gz','rb') as f, gzip.open(train/'sessions.jsonl.gz','wb') as g:
        rows=list(itertools.islice(f,24)); g.writelines(rows); ids={json.loads(row)['id'] for row in rows}
        clips=[]
        for row in itertools.islice(f,2):
            s=json.loads(row); assert s['id'] not in ids; ids.add(s['id']); text=s['text']; end=text.index('<|eot_id|>',text.index('</tool_call>'))+len('<|eot_id|>'); start=text.rindex('<|start_header_id|>assistant',0,end)
            clips.append(dict(id=s['id'], text=text[max(0,start-256):end]))
    assert len(ids)==26; (out/'clips.jsonl').write_text(''.join(json.dumps(x)+'\n' for x in clips)); (out/'home').mkdir(); (out/'tmp').mkdir()
    allowed=['/usr','/etc','/sys','/proc','/dev','/task',sys.prefix,sys.base_prefix,recipe,Path(__file__).resolve().parent,out]
    args=['setpriv','--no-new-privs','--landlock-access','fs:read-file,read-dir']
    for p in allowed: args+=['--landlock-rule',f'path-beneath:read-file,read-dir:{p}']
    env=dict(os.environ,CUDA_VISIBLE_DEVICES='',PYTHONPATH='/task',GLOO_SOCKET_IFNAME='lo',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',RAYON_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',PYTHONDONTWRITEBYTECODE='1',NANOTB_MODE='speedrun',HOME=str(out/'home'),TMPDIR=str(out/'tmp'),NANOTB_TOKENIZER='/task/tokenizer/tokenizer.json')
    subprocess.run([*args,sys.executable,'-I','-B',str(Path(__file__).resolve()),'--inside',recipe,out],env=env,cwd=out,check=True,timeout=420)


def run(recipe,out):
    try:
        with open('/data/train/tokens.bin','rb'): raise AssertionError('Read guard inactive')
    except PermissionError: pass
    import torch
    torch.set_num_threads(1); assert not torch.cuda.is_available(); sys.path.append('/task'); from nanotb import score
    with socket.socket() as sock: sock.bind(('127.0.0.1',0)); port=sock.getsockname()[1]
    ck=out/'out'; cmd=[sys.executable,'-I','-m','torch.distributed.run',f'--master-port={port}','--master-addr=127.0.0.1',f'--nproc-per-node={WORLD}',str(recipe/'train.py'),'--data',str(out/'data'),'--out',str(ck),*FLAGS]
    with (out/'train.log').open('x') as f: subprocess.run(cmd,stdout=f,stderr=subprocess.STDOUT,check=True,timeout=320)
    log=(out/'train.log').read_text(); losses=[float(x) for x in re.findall(r'^step=\s*\d+ .*?loss=(\S+)',log,re.M)]; steps=6 if WORLD==2 else 2; assert len(losses)==steps and all(map(math.isfinite,losses)),losses
    cfg=json.loads((ck/'config.json').read_text()); m=cfg['model']; ts=cfg['train_summary']; assert m['layers']==12 and m['loop_num_passes']==1 and m['use_canon_d'] and ts['steps']==steps
    stages=[(r['T'],r['B'],r['steps']) for r in ts['stages']]; assert stages==([(256,4,2),(512,2,3),(512,4,1)] if WORLD==2 else [(32,8,2)]),stages
    state=torch.load(ck/'model.pt',map_location='cpu',weights_only=True); assert all(t.isfinite().all() for t in state.values()); wrapper=score.load_model(str(recipe),str(ck),torch.device('cpu')); net=wrapper.model
    reloaded=net.state_dict(); assert state.keys()==reloaded.keys() and all(torch.equal(v,reloaded[k]) for k,v in state.items())
    gains={k:v for k,v in state.items() if k.endswith(('post_attn_scale','post_mlp_scale'))}; assert len(gains)==24 and all((v!=(2. if k.endswith('attn_scale') else .5)).any() for k,v in gains.items())
    # Negative control: deleting one learned tensor must invalidate strict reload.
    missing=next(iter(gains)); bad=dict(state); del bad[missing]
    try: net.load_state_dict(bad,strict=True)
    except RuntimeError as e: assert missing in str(e)
    else: raise AssertionError('missing gain accepted')
    r=score.run(str(recipe),str(ck),str(out/'clips.jsonl'),str(out/'score.json'),gpus=0,max_window=128,causal=True,stateless=True,tta=False)
    checks={k:r[k] for k in ('offsets_check','roundtrip_check','causal_check','stateless_check')}; assert all(checks.values()) and r['causal']['checks'] and not r['stateless']['skipped'] and r['sessions']==2 and r['bytes_tool_args']>0 and math.isfinite(r['bpb_tool_args'])
    summary=dict(world_size=WORLD,backend='gloo',flags=FLAGS,train_sessions=24,score_sessions=2,source='disjoint clips from train rows 24 and 25; rows 0..23 training; no extra corpus in fixture',guard='Landlock no /data; negative access control passed',stage_T_B_steps=stages,losses=losses,strict_reload_tensors=len(state),changed_gain_vectors=len(gains),missing_gain_rejected=True,bytes_tool_args=r['bytes_tool_args'],checks=checks)
    (out/'smoke.json').write_text(json.dumps(summary,indent=2)+'\n'); print(json.dumps(summary))


if __name__=='__main__':
    a=sys.argv[1:]; inside=a[0]=='--inside'; (run if inside else launch)(*(Path(p).resolve() for p in (a[1:] if inside else a)))
