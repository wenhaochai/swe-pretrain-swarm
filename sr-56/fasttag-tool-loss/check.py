"""Train and score a reduced configuration from the verified archive, without source edits."""
import gzip
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import tarfile
import tempfile

import numpy as np
import torch

repo, archive, data = [Path(s).resolve() for s in sys.argv[1:]]
here = Path(__file__).resolve().parent
manifest = json.loads((here.parent/'fasttag-safe-900'/'archive.json').read_text())
sha = lambda data: hashlib.sha256(data).hexdigest()
assert sha(archive.read_bytes()) == manifest['sha256']
source = subprocess.check_output(['git','-C',str(repo),'show','2ed06198:sr-56/fasttag-late-meta/check.py'])
assert sha(source) == 'b7b681d3a2a23be2a0927a0b8ae67dd64eacc9b92f2f1e52f95e524c96dbba7b'
# The inherited train-only fixture builder takes its paths from argv; it does not export the code.
h = {}; exec(compile(source.split(b'torch.set_num_threads(1);')[0], 'late_meta_fixture', 'exec'), h)
os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4]); torch.set_num_threads(1)
with tempfile.TemporaryDirectory() as td:
    root=Path(td); src=root/'payload'; src.mkdir(); ds=root/'fixture'; out=root/'ckpt'
    with tarfile.open(archive) as t:
        members=t.getmembers(); assert len(members)==8 and {m.name for m in members}==set(manifest['members'])
        for m in members:
            assert m.isfile() and Path(m.name).name==m.name and m.name.endswith('.py')
            raw=t.extractfile(m).read(); assert sha(raw)==manifest['members'][m.name]; (src/m.name).write_bytes(raw)
    meta=h['fixture'](ds)
    with gzip.open(ds/'train/sessions.jsonl.gz','wt') as f:
        for row in meta: f.write(json.dumps(row)+'\n')
    env=dict(os.environ,NANOTB_MODE='speedrun',NANOTB_ROOT='/task',NANOTB_TOKENIZER=str(ds/'tokenizer.json'),CUDA_VISIBLE_DEVICES='',GLOO_SOCKET_IFNAME='lo',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',RAYON_NUM_THREADS='1');env.pop('NANOTB_TRAIN_SECONDS',None)
    seed = int(os.environ['CHECK_SEED']); weight = float(os.environ['CHECK_WEIGHT'])
    assert seed in (56,57) and weight in (0.055,0.11)
    flags=[*h['ns']['FLAGS'], '--max_steps','16','--w_tool',str(weight),'--ptr_enable','1','--ptr_steps','1','--ptr_force_save','1']
    # Request isolated mode for launcher and workers (run.py --no-python uses the explicit executable).
    cmd=[sys.executable,'-IB','-m','torch.distributed.run','--standalone','--local-addr=127.0.0.1','--nproc_per_node=2','--no-python',sys.executable,'-IB',str(src/'train.py'),'--data',str(ds),'--out',str(out),'--seed',str(seed),*flags]
    log=root/'trainer.log'
    with log.open('w') as f:
        p=subprocess.Popen(cmd,cwd=root,env=env,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        try: p.wait(timeout=300)
        finally:
            if p.poll() is None: os.killpg(p.pid,signal.SIGKILL);p.wait()
    if p.returncode: raise RuntimeError(log.read_text()[-6000:])
    cfg=json.loads((out/'config.json').read_text());s=cfg['train_summary'];assert s['pointer']['saved'] and s['steps']==16 and not cfg['dyn_eval']['enabled']
    clock=[json.loads(x) for x in (out/'clock.jsonl').read_text().splitlines()];steps=[x for x in clock if 'dt' in x];assert [x['step'] for x in steps]==list(range(1,17)) and abs(steps[-1]['total']-s['clock_s'])<.001 and clock[0]['world_size']==2
    sys.path[:0]=[str(src),'/task']; import train
    from nanotb import score
    from collections import defaultdict
    from nanotb.appl import decode_offsets
    from nanotb.bpb import plan, window_len
    import re

    model = score.load_model(str(src/'model.py'), str(out), torch.device('cpu'))
    limit = window_len(model, max_window=512)
    toks, offs = train.load_source_tokens(str(data/'train'))
    decoder = train.SourceDecoder(str(data/'tokenizer/tokenizer.json'))
    header = re.compile(r'<\|start_header_id\|>([^<]+)<\|end_header_id\|>')
    def target(text):
        spans = score.tool_args_spans(text, score.tool_call_spans(text, score.assistant_spans(text)))
        return tuple(text[a:b] for a,b in spans)

    # Swap complete preceding messages between different sessions at the same token length.
    pending = defaultdict(list); examples = []; seen = set(); inspected = 0
    for i in np.random.default_rng(5601).permutation(len(offs)):
        if i < len(meta): continue
        inspected += 1
        text = decoder.decode_body(toks, *map(int, offs[i]))[0]
        heads = {m.start(): j for j,m in enumerate(header.finditer(text))}; positions = list(heads)
        for turn in score.ASST_RE.finditer(text):
            j = heads.get(turn.start(), 0)
            if not j: continue
            prefix = text[positions[j-1]:turn.start()]; reply = turn.group()
            if len(prefix)>1200 or len(reply)>1200 or prefix in seen or not prefix.rstrip().endswith('<|eot_id|>'): continue
            if header.match(prefix)[1] not in ('tool','user') or not target(reply): continue
            pids = list(model.tokenize(prefix)); rids = list(model.tokenize(reply)); key = len(pids)
            if not 16 <= key <= 128 or key+len(rids)>limit: continue
            if list(model.tokenize(prefix+reply)) != pids+rids: continue
            seen.add(prefix); rec = (prefix,reply)
            if pending[key]:
                peer = pending[key].pop(); examples.extend([(rec,peer[0]),(peer,prefix)])
            else: pending[key].append(rec)
            break
        if len(examples)==48: break
        if inspected>=2000: break
    assert len(examples)==48, (len(examples), inspected)
    by_arm = {k:[] for k in ('bare','natural','rotated')}; nbytes=0; ntarget=0
    for j, ((prefix,reply), other) in enumerate(examples):
        truth = target(reply); nbytes += sum(len(x.encode()) for x in truth); signature=None; lengths=[]
        for k, ctx in [('bare',''),('natural',prefix),('rotated',other)]:
            text=ctx+reply; ids=list(model.tokenize(text)); lengths.append(len(ids))
            assert target(text)==truth and len(plan(len(ids),limit,model.bos_id,ids[0]))==1
            off=decode_offsets(model,ids,text); spans=score.tool_args_spans(text,score.tool_call_spans(text,score.assistant_spans(text)))
            chosen=np.flatnonzero(score.model_output_mask(text,off,spans)); assert chosen.size and chosen[0]>0
            sig=[(ids[x],int(off[x,0])-len(ctx),int(off[x,1])-len(ctx)) for x in chosen]
            if signature is None: signature=sig; ntarget+=len(sig)
            else: assert sig==signature
            if k!='bare': assert list(model.tokenize(ctx))+list(model.tokenize(reply))==ids
            by_arm[k].append({'id':str(j),'text':text})
        assert lengths[1]==lengths[2] and prefix!=other
    del model
    result={}
    for k in ('natural','bare'):
        docs=by_arm[k]
        path=root/(k+'.jsonl');path.write_text(''.join(json.dumps(doc)+'\n' for doc in docs))
        r=score.worker(str(src/'model.py'),str(out),str(path),0,1,None,device=torch.device('cpu'),max_window=512,causal=True,stateless=True)
        assert r['sessions']==48 and r['bytes_args']==nbytes and np.isfinite(r['bits_args']) and r['bits_args']>0
        assert r['causal']['ok'] and r['causal']['checks'] and r['stateless']['ok'] and not r['stateless']['skipped'] and not r['test_time_adaptation'] and not r['offset_failures'] and not r['roundtrip_failures']
        result[k]=dict(bits=r['bits_args'],bpb=r['bits_args']/nbytes,tokens=r['tokens'],causal_checks=len(r['causal']['checks']))
    report=dict(archive=manifest['sha256'],seed=seed,w_tool=weight,steps=s['steps'],padded=s['total_tokens'],
                stage_steps=[x['steps'] for x in s['stages']],tokenizer=sha((out/'custom_tok.json').read_bytes()),
                model=sha((out/'model.pt').read_bytes()),inspected=inspected,sessions=48,arg_bytes=nbytes,arg_tokens=ntarget,
                natural_fixture=sha((root/'natural.jsonl').read_bytes()),arms=result)
    print(json.dumps(report,indent=2))
