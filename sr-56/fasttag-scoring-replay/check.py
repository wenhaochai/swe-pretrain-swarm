"""Test two fresh six-update checkpoints; no dev reads or BPB estimate."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


def digest(data):
    return hashlib.sha256(data).hexdigest()


def probe(src, ckpt):
    import numpy as np
    import torch
    assert digest(Path('/task/nanotb/bpb.py').read_bytes())=='fc3cce670ef2a5a1115d01c00797f7c8495f975a2393ddbbbc5c5c96921f6ea3'
    sys.path.insert(0,'/task');from nanotb import bpb
    sys.path.insert(0,str(src));import model
    device=torch.device('cpu');torch.set_num_threads(1);runner=model.load(str(ckpt),device)
    assert runner.bos_id is None and runner.pointer is None and not runner.dyn_cfg['enabled']
    text='<|start_header_id|>assistant<|end_header_id|>\n<tool_call>{"path":"résumé/軸🐈", "note":"é"}</tool_call>\n'
    cases=['', 'x', text, '<|begin_of_text|>'+text*3, 'different\n'+text*5]
    batches=[runner.tokenize(t) for t in cases]; rows=[]
    probe=bpb.stateless_probe_init(runner,batches[2],device,max_window=64)
    for t,ids in zip(cases,batches):
        offsets=runner.token_offsets(t);assert runner.detokenize(ids)==t and len(offsets)==len(ids)
        if ids:assert offsets[0][0]==0 and offsets[-1][1]==len(t) and all(0<=a<=b<=len(t) for a,b in offsets)
        bits=bpb.token_bits(runner,ids,device,max_window=64);windows=bpb.plan(len(ids),bpb.window_len(runner,64),runner.bos_id,ids[0]) if ids else []
        assert np.isfinite(bits[1:]).all() and (not len(bits) or np.isnan(bits[0]))
        rows.append(dict(tokens=len(ids),windows=len(windows),first_text_bos=bool(ids and ids[0]==runner.tok.bos_id),id_offsets_sha=digest(json.dumps([ids,offsets]).encode()),bits_sha=digest(bits.tobytes())))
    assert rows[3]['first_text_bos'] and rows[3]['windows']>1 and rows[4]['windows']>1
    after=bpb.stateless_probe_check(runner,probe,device);causal=bpb.causal_check(runner,batches[-1],device,seed=56,max_window=64)
    assert after['ok'] and not after['skipped'] and causal['ok']
    print(json.dumps(dict(rows=rows,stateless_diff=after['max_diff'],causal_diff=causal['max_diff'],perturbations=len(causal['checks']))))


if __name__=='__main__' and sys.argv[1]=='--probe':
    probe(*map(Path,sys.argv[2:]))
elif __name__=='__main__':
    lib,parent,candidate,data=map(lambda s:Path(s).resolve(),sys.argv[1:]);assert digest(lib.read_bytes())=='6b4fc53cbc450d3066ba6628a9dc465499529a0c06f060a3c9f0ca9d57d97f5c'
    spec=importlib.util.spec_from_file_location('stage_fixture',lib);r=importlib.util.module_from_spec(spec);spec.loader.exec_module(r)
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp);os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4]);split=root/'fixture';nt=r.fixture(data,split);arms=[]
        for k,archive in enumerate((parent,candidate)):
            src=root/f'src{k}';out=root/f'ckpt{k}';r.export(archive,k,src);train=r.train(src,out,split,56,root)
            t=time.perf_counter();p=subprocess.run([sys.executable,'-IB',str(Path(__file__).resolve()),'--probe',str(src),str(out)],text=True,capture_output=True,env=dict(os.environ,CUDA_VISIBLE_DEVICES='',NANOTB_ROOT='/task',OMP_NUM_THREADS='1'))
            if p.returncode:raise RuntimeError(p.stderr[-3000:]+p.stdout[-1000:])
            arms.append(dict(probe=json.loads(p.stdout.strip().splitlines()[-1]),wall_process_s=time.perf_counter()-t,exposure=train['tokens'],losses=train['losses']))
        for field in ('probe','exposure','losses'):assert arms[0][field]==arms[1][field]
        print(json.dumps(dict(source_tokens=nt,arms=arms),indent=2))
