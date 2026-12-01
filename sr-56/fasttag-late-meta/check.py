"""Force scanner visibility to change at the second handoff; do not fake its result."""
import gzip
import hashlib
import itertools
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile

import numpy as np
import torch

repo,archive,data=map(lambda s:Path(s).resolve(),sys.argv[1:])
old=subprocess.check_output(['git','-C',str(repo),'show','59c300c7:sr-56/fasttag-stage-replay/check.py']);assert hashlib.sha256(old).hexdigest()=='6b4fc53cbc450d3066ba6628a9dc465499529a0c06f060a3c9f0ca9d57d97f5c'
ns={'__name__':'stage_fixture'};exec(compile(old,'stage_fixture','exec'),ns)

def fixture(root):
    split=root/'train';split.mkdir(parents=True);(root/'tokenizer.json').symlink_to(data/'tokenizer/tokenizer.json'); src=np.memmap(data/'train/tokens.bin',np.uint32,'r');offs=np.load(data/'train/offsets.npy',allow_pickle=False);tok=ns['Tokenizer'].from_file(str(root/'tokenizer.json'));sh=tok.token_to_id('<|start_header_id|>');role=tok.encode('tool',add_special_tokens=False).ids;end=0;edges=[];meta=[]
    with gzip.open(data/'train/sessions.jsonl.gz','rt') as f,(split/'tokens.bin').open('wb') as g:
        for (a,b),line in zip(offs[:112],f):
            rec=json.loads(line); row=src[a:b]; pos=next((int(i) for i in np.flatnonzero(row==sh) if row[i+1:i+1+len(role)].tolist()==role),0); part=row[max(0,pos-256):pos+1024];part.tofile(g);edges.append([end,end+len(part)]);end+=len(part);meta.append({k:rec.get(k) for k in ('resolved','repo_key','repo','instance_id')})
    np.save(split/'offsets.npy',np.asarray(edges,np.int64));assert len(meta)==112;return meta

def instrument(src):
    p=src/'train.py';s=p.read_text();assert hashlib.sha256(s.encode()).hexdigest()=='3e79a1036fb01190cebedc9b10a7a74fd798e449db2aaf63e9c71e7bfeac15e8'
    a='        if self._proc is None:\n            return self.result, self.elapsed_s, self.error';b='''        self._probe_polls = getattr(self, '_probe_polls', 0) + 1
        print('[probe_poll]', self._probe_polls, flush=True)
        if self._probe_polls <= 2:
            return None, time.perf_counter() - self._t0, 'running'
'''+a
    c='                                act_m2 = _slice_raw_meta(raw_m2)';d=c+'''
                                res, repos, inst = act_m2
                                with open(os.path.join(args.out,'probe.json'),'w') as pf:
                                    json.dump([doc_indices.tolist(),res.tolist(),repos,inst],pf)
'''
    for x,y in ((a,b),(c,d)):
        assert s.count(x)==1;s=s.replace(x,y)
    p.write_text(s)

torch.set_num_threads(1);os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4]);results=[]
with tempfile.TemporaryDirectory() as tmp:
    root=Path(tmp);src=root/'src';ns['export'](archive,1,src);instrument(src);ds=root/'fixture';meta=fixture(ds)
    for good in (True,False):
        # Only metadata changes; the mismatched case deliberately lacks the final row.
        with gzip.open(ds/'train/sessions.jsonl.gz','wt') as f:
            for m in (meta if good else meta[:-1]):f.write(json.dumps(m)+'\n')
        out=root/('valid' if good else 'short');env=dict(os.environ,NANOTB_ROOT='/task',NANOTB_TOKENIZER=str(ds/'tokenizer.json'),CUDA_VISIBLE_DEVICES='',OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',TOKENIZERS_PARALLELISM='false',RAYON_NUM_THREADS='1');cmd=[sys.executable,'-IB',str(src/'train.py'),'--data',str(ds),'--out',str(out),'--seed','56',*ns['FLAGS']];p=subprocess.run(cmd,cwd=root,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True)
        if p.returncode:raise RuntimeError(p.stdout[-7000:])
        s=json.loads((out/'config.json').read_text())['train_summary']; polls=re.findall(r'^\[probe_poll\] (\d+)',p.stdout,re.M);assert polls[:3]==['1','2','3'];assert '(96/112 docs' in p.stdout and '(err=running)' in p.stdout
        stages=[a['steps'] for a in s['stages']];assert stages==[2,3,1] and s['total_tokens']==3584
        if good:
            ids,res,repos,inst=json.loads((out/'probe.json').read_text());assert ids==np.linspace(0,len(meta)-1,96,dtype=np.int64).tolist();expected=[meta[i] for i in ids];assert res==[-1 if m['resolved'] is None else int(bool(m['resolved'])) for m in expected] and repos==[m['repo_key'] or m['repo'] or '' for m in expected] and inst==[m['instance_id'] or '' for m in expected];assert s['selection']['meta_hotswapped'] and '[meta_hotswap] meta_s=' in p.stdout
        else:
            assert not (out/'probe.json').exists() and 'count_mismatch:111!=112' in p.stdout and '[meta_hotswap] kept_intrinsic' in p.stdout and 'meta_hotswapped' not in s['selection']
        weights=torch.load(out/'model.pt',map_location='cpu',weights_only=True);assert all(torch.isfinite(t).all() for t in weights.values());fisher=torch.load(out/'head_fisher.pt',map_location='cpu',weights_only=True);assert torch.isfinite(fisher).all();results.append(dict(case='late_valid' if good else 'late_count_mismatch',polls=polls,stage_steps=stages,exposure=s['total_tokens'],selection=s['selection'],projected_rows=len(ids) if good else 0,finite_model_tensors=len(weights),finite_fisher=True));print('checked',results[-1]['case'],file=sys.stderr,flush=True)
print(json.dumps(results,indent=2))
