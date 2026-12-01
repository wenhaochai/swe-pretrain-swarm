"""Compare the actual CPU trainer with a binding auxiliary top-k; not a timer."""
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import sys
import tempfile

import torch

here = Path(__file__).resolve().parent
old = here.parent / 'fasttag-shift-steps/check.py'
assert hashlib.sha256(old.read_bytes()).hexdigest() == 'bf46eddef4144991ea8225c557c32c1198d87d7650c2dcc6844f64f0131f8a17'
spec = importlib.util.spec_from_file_location('replay', old)
replay = importlib.util.module_from_spec(spec)
spec.loader.exec_module(replay)
replay.FLAGS += ['--mtp_cap', '32']

snapshot = '''            if snapshot:
                state = {'adapter': mtp_mod.state_dict(), 'clipped_or_idle_grad': {n:p.grad for n,p in mtp_mod.named_parameters()}, 'adamw': mtp_opt.state_dict(), 'selectors': {}, 'cutoffs': {}}
                if mtp_active:
                    for name, dense, idx, weights in [('h2', w2_cand, idx2, w2_sel), ('h3', w3_cand, idx3, w3_sel)]:
                        cut = weights.min()
                        state['selectors'][name] = (idx, weights)
                        state['cutoffs'][name] = dict(n=dense.numel(), positive=int((weights>0).sum()), k=idx.numel(), cut=float(cut), tied_chosen=int((weights==cut).sum()), tied_available=int((dense==cut).sum()))
                torch.save(state, os.path.join(args.out, f'snapshot-{step}.pt'))
'''

def add_snapshots(dst):
    path = dst / 'train.py'; s = path.read_text()
    for key, value in [('batch_mult: float = 1.0, prof_tag=None,', 'batch_mult: float = 1.0, prof_tag=None, snapshot=False,'), ('batch_mult=cur_batch_mult, prof_tag=prof_tag,','batch_mult=cur_batch_mult, prof_tag=prof_tag, snapshot=True,'), ('            return loss_main, st, m2, m3', snapshot+'            return loss_main, st, m2, m3')]:
        assert s.count(key) == 1
        s = s.replace(key, value)
    path.write_text(s)


def compare(a,b):
    if isinstance(a, torch.Tensor):
        assert type(a)==type(b) and a.dtype==b.dtype and a.shape==b.shape and torch.equal(a,b)
        return 1
    if isinstance(a, dict):
        assert a.keys()==b.keys(); return sum(compare(a[k],b[k]) for k in a)
    if isinstance(a,(list,tuple)):
        assert type(a)==type(b) and len(a)==len(b); return sum(compare(x,y) for x,y in zip(a,b))
    assert a==b; return 0


def load(path):
    return torch.load(path, map_location='cpu',weights_only=True)

def compare_outputs(out,seed):
    steps=[]; arms=[]
    for d in out:
        raw=json.loads((d/"config.json").read_text())["train_summary"]
        arms.append(dict(tokens=raw["total_tokens"],selection=raw["selection"],counts=raw["probe_counts"],tok=hashlib.sha256((d/"custom_tok.json").read_bytes()).hexdigest(),stages=[{k:t[k] for k in ("T","B","steps","handoff") if k in t} for t in raw["stages"]]))
    compare(*arms)
    for step in range(1,7):
        a,b=[load(d/f'snapshot-{step}.pt') for d in out]; fields={k:compare(a[k],b[k]) for k in a}; assert a.keys()==b.keys()
        cut=a['cutoffs']; assert bool(cut)==(step<=4)
        for stats in cut.values(): assert stats['n']>stats['k']==32
        steps.append(dict(fields=fields,cutoffs=cut,adam_steps=[v['step'].item() for v in a['adamw']['state'].values()]))
    assert any(v['positive'] and v['tied_available']>v['tied_chosen'] for s in steps for v in s['cutoffs'].values())
    finals={f:compare(*(load(d/f) for d in out)) for f in ('model.pt','head_fisher.pt')}
    return dict(seed=seed,summary=arms[0],steps=steps,finals=finals)

if __name__ == "__main__":
    archive, data = [Path(p).resolve() for p in sys.argv[1:]]
    patch = here.parent / 'fasttag-mtp-shift/train.patch'
    torch.set_num_threads(1)
    os.sched_setaffinity(0,sorted(os.sched_getaffinity(0))[:4])
    with tempfile.TemporaryDirectory() as tmp:
        root=Path(tmp); fixture=root/'fixture'; nt=replay.fixture(data,fixture); src=[root/'base',root/'shift']; rows=[]
        for arm,dst in enumerate(src):
            replay.export(archive,arm,dst); replay.instrument(dst,arm,patch); add_snapshots(dst)
        for seed,order in [(56,[0,1]),(57,[1,0])]:
            out=[root/f'out-{seed}-{arm}' for arm in range(2)]; summaries=[None,None]; steps=[]
            for arm in order:
                summary=replay.train(src[arm],out[arm],fixture,seed,root); summary.pop('timing'); summaries[arm]=summary
            compare(*summaries)
            rows.append(compare_outputs(out,seed))
        print(json.dumps(dict(source_tokens=nt,rows=rows),indent=2))
