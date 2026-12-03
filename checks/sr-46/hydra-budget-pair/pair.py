"""Paired from-scratch comparison of row count vs feature width in H2a.

Use the original workspace layout required by msar-light-screen46/screen.py;
pass its location and a new JSON output path. No checkpoints or tokenizers saved.
"""
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import sys


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def run(harness, dest):
    assert not dest.exists()
    assert digest(harness) == 'ca63ab04006bfc9f6841ba1d6ab640738d7db1d6213bb93b6fd0cc52051fa662'
    spec = importlib.util.spec_from_file_location('paired_harness', harness)
    h = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(h)
    s, torch = h.stage, h.torch
    panel = s.load_train_panel_eos('s2', 220, 240, 14, 202604)
    assert sum(p[2] for p in panel[-1].values()) == 3924
    h2a = 'H2a_hydramem_source'
    ref = json.loads(h.STAGE.with_suffix('.json').read_bytes())[h2a]
    cfg = h.config(*panel[:3]); nwin = (len(panel[3])-1)//h.T
    report = dict(script_sha256=digest(Path(__file__)), harness_sha256=digest(harness),
                  stage_sha256=digest(h.STAGE), seeds=[42,43], training_steps=h.STEPS,
                  training_targets=h.T*h.B*h.STEPS, panel='s2', validation_repos=14,
                  control='4096 rows, total width 160', candidate='8192 rows, total width 80', runs={})
    shapes = {}
    def setup(cfg, arm, seed):
        rows, width = {'control':(4096,160), 'candidate':(8192,80)}[arm]
        m = s.HydraStage5Inkling(cfg, h2a)
        if arm == 'candidate':
            m.memory = s.EosHydraNgramMemory(cfg['vocab'], cfg['hidden'], rows=rows,
                                              ngram_dim=width//2, eps=m.c['eps'])
        m.init_weights(seed)
        shapes[arm] = dict(table_shapes=[list(t.weight.shape) for t in m.memory.tables],
                           table_params=sum(t.weight.numel() for t in m.memory.tables),
                           projection_params=m.memory.ngram_proj.weight.numel())
        return m, s.HydraStage5Opt(m)
    h.setup = setup
    for seed in report['seeds']:
        rng = h.np.random.default_rng(seed+5555)
        sched = [rng.choice(nwin, size=h.B, replace=False) for _ in range(h.STEPS)]
        a,_ = setup(cfg,'control',seed); b,_ = setup(cfg,'candidate',seed)
        ap = {k:t for k,t in a.named_parameters() if not k.startswith('memory.')}
        bp = {k:t for k,t in b.named_parameters() if not k.startswith('memory.')}
        assert ap.keys() == bp.keys() and all(torch.equal(v,bp[k]) for k,v in ap.items())
        with torch.no_grad():
            ids=torch.arange(20); ids[8]=cfg['eos_id']; cu,_=h.MB.doc_boundaries(ids[None],cfg['eos_id'])
            assert torch.equal(a.hidden(ids,cu), b.hidden(ids,cu))
        del a,b,ap,bp,_
        cell=report['runs'][str(seed)]={}
        for arm in ('control','candidate'):
            r=h.one('s2',panel,arm,seed,sched)
            assert len(r['repos'])==14 and sum(v['scored_bytes'] for v in r['repos'].values())==r['scored_bytes']==3924
            assert math.isclose(sum(v['nats'] for v in r['repos'].values())/math.log(2)/r['scored_bytes'],r['bpb'],abs_tol=1e-10)
            if arm=='control': assert abs(r['bpb']-ref[f's2_{seed}'])<1e-5
            assert not s._DEV_EVENTS
            cell[arm]={k:r[k] for k in ('bpb','nats','scored_bytes','wall_seconds')}
            cell[arm]['repo_bpb']=[v['bpb'] for _,v in sorted(r['repos'].items())]
            if arm=='candidate':
                cell['delta']=cell[arm]['bpb']-cell['control']['bpb']
                cell['repo_wins']=sum(x<y for x,y in zip(cell[arm]['repo_bpb'],cell['control']['repo_bpb']))
            report['shapes']=shapes
            tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n');tmp.replace(dest)
            print(seed,arm,r['bpb'],flush=True)


if __name__=='__main__':
    run(*map(Path,sys.argv[1:]))
