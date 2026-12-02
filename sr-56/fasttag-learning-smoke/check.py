"""Step-zero vs step-six argument bits, on identical session-disjoint train excerpts."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import time

import numpy as np
import torch

here = Path(__file__).resolve().parent
parent = (here.parent/'fasttag-stage-replay/check.py').read_bytes()
assert hashlib.sha256(parent).hexdigest() == '6b4fc53cbc450d3066ba6628a9dc465499529a0c06f060a3c9f0ca9d57d97f5c'
h = {'__name__': 'fixture'}; exec(compile(parent, 'stage_fixture', 'exec'), h)
archive, data = map(lambda p: Path(p).resolve(), sys.argv[1:])
os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4]); torch.set_num_threads(1)
with tempfile.TemporaryDirectory() as tmp:
    root = Path(tmp); src = root/'src'; fixture = root/'fixture'; h['export'](archive, 1, src)
    n = h['fixture'](data, fixture)
    path = src/'train.py'; s = path.read_text(); tag = '        first_batch = loader.next(device)'
    assert s.count(tag)==1
    path.write_text(s.replace(tag, '        torch.save(model.state_dict(), os.path.join(args.out,"initial.pt"))\n'+tag))
    sys.path[:0] = [str(src), '/task']; import train
    from nanotb import score
    toks, offs = train.load_source_tokens(str(data/'train')); decoder = train.SourceDecoder(str(data/'tokenizer/tokenizer.json'))
    excluded = set(np.linspace(0,len(offs)-1,min(96,len(offs)),dtype=int)); docs=[]; bytes_total=0
    for i in np.random.default_rng(5600).permutation(len(offs)):
        if i in excluded: continue
        text = decoder.decode_body(toks,*map(int,offs[i]))[0]
        for match in score.ASST_RE.finditer(text):
            turn = match.group()
            if not 128 <= len(turn.encode('utf-8')) <= 1024: continue
            ab = score.span_bytes(turn, score.tool_args_spans(turn,score.tool_call_spans(turn,score.assistant_spans(turn))))
            if ab:
                docs.append({'id':str(i),'text':turn}); bytes_total+=ab; break
        if len(docs)==16: break
    assert len(docs)==16 and len({x['id'] for x in docs})==16
    sessions = root/'excerpts.jsonl'; sessions.write_text(''.join(json.dumps(d)+'\n' for d in docs))
    rows=[]
    for seed in (56,57):
        out=root/f'final{seed}'; init=root/f'initial{seed}'; init.mkdir()
        start=time.perf_counter(); run=h['train'](src,out,fixture,seed,root); proc_s=time.perf_counter()-start
        cfg=json.loads((out/'config.json').read_text()); assert not cfg['dyn_eval']['enabled'] and not (out/'pointer.pt').exists()
        for name in ('config.json','custom_tok.json','head_fisher.pt'): shutil.copyfile(out/name,init/name)
        os.rename(out/'initial.pt',init/'model.pt'); scores=[]
        for ckpt in (init,out):
            r=score.worker(str(src/'model.py'),str(ckpt),str(sessions),0,1,None,device=torch.device('cpu'),max_window=512,stateless=True,causal=True)
            assert r['sessions']==16 and r['bytes_args']==bytes_total and r['bits_args']>0 and not r['roundtrip_failures'] and not r['offset_failures']
            assert not r['test_time_adaptation'] and r['causal']['ok'] and r['causal']['checks'] and r['stateless']['ok'] and not r['stateless']['skipped']
            scores.append({k:r[k] for k in ('tokens','scored_tokens','bytes_args','bits_args')} | {'bpb_args':r['bits_args']/r['bytes_args']})
        assert all(scores[0][k]==scores[1][k] for k in ('tokens','scored_tokens','bytes_args'))
        rows.append(dict(seed=seed,scores=scores,delta=scores[1]['bpb_args']-scores[0]['bpb_args'],exposure=run['tokens'],steps=cfg['train_summary']['steps'],trainer_process_s=proc_s)); print('checked',rows[-1],file=sys.stderr,flush=True)
    print(json.dumps(dict(fit_source_tokens=n,probe_turns=len(docs),rows=rows),indent=2))
