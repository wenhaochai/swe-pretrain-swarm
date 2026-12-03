"""Verify anonymous aggregates from disk; no corpus access or model instantiation."""
import hashlib
import json
import math
import sys
from pathlib import Path
import numpy as np

D = Path(__file__).resolve().parent
H = D.parent/'hydra-head51246'
SEEDS = (46211, 46212)
SHA = {
    46211: ('ec95f7faa562299e7fe0d398e7567ce03aea3862f90347ce3b85ae90156180c2', '632bbf144d2f6e20bf4987d31044b19582596cca652896c71497db1070f042e1', '9775255c15aa427490a14e56ee27be2a3e89fa69357bfc46805eb7ba7e68e836'),
    46212: ('91e383753955b6724c95821ca5297b83e86f1884c998e76029893d141249d6a6','4fbeb962d8c5519d2d99d8507d686b81ef2eb8fd6fab45a3ecfac27e3287d03b','526454bf3108f0ee70b2e26cfebe506586a7c0a3bdbd36db5b61dd961842cf58'),
}
sha = lambda raw: hashlib.sha256(raw).hexdigest()
def load(path, pin=None):
    raw = path.read_bytes()
    if pin: assert sha(raw)==pin, path
    return json.loads(raw)

assert sys.flags.isolated and sys.flags.dont_write_bytecode and not sys.flags.optimize
assert sys.argv[1:] in ([], ['--prefix'])
prefix = bool(sys.argv[1:]); ages = [256] if prefix else [256,512]
runner = '1ecdf8ae497be791c20950f32da2bcc2f5766e0c121e9c9162af65988ea59ff3'
assert sha((D/'run.py').read_bytes()) == runner
panels = {'transfer':(32,[7962,3002,29702]), 'original':(14,[3924,1562,12746])}
records = {}; counts = None
for seed in SEEDS:
    aligned, half, zero = (load(f, pin) for f,pin in zip([H/f'{seed}-aligned.json',H/f'{seed}-half.json',D.parent/'hydra-headhalf46'/f'{seed}.json'], SHA[seed], strict=True))
    labels = ['aligned','half','gain']
    assert aligned['arm']=='aligned' and half['arm']=='half' and half['runs']['256']==zero['runs']['256']
    if counts is None: counts = aligned['counts']
    assert counts == aligned['counts'] == half['counts'] == zero['counts']
    for panel,(n,den) in panels.items():
        c = np.array(counts[panel]); assert c.shape==(n,3) and (c>0).all() and c.sum(axis=0).tolist()==den
    ix=np.random.default_rng(seed).integers(0,1469,(512,2)); hashes=[sha(x.astype('<i8').tobytes()) for x in np.split(ix,2)]
    assert aligned['schedule_sha']==half['schedule_sha']==hashes
    for age in ages:
        g=load(D/(f'{seed}-gain.prefix.json' if age==256 else f'{seed}-gain.json'))
        assert (g['seed'],g['arm'],g['cpu'],g['updates'],g['runner'],g['dev_events'])==(seed,'gain',34+SEEDS.index(seed),age,runner,0)
        assert g['control_sha']==SHA[seed][2] and g['trajectory_sha']==dict(zip(labels[:2],SHA[seed][:2]))
        assert g['schedule_sha']==hashes and g['counts']==counts and g['seconds']>0
        assert g['runs']['0']==zero['runs']['0'] and set(g['runs'])=={str(t) for t in (0,256,512) if t<=age}
        assert set(g['trace'])=={str(t) for t in (0,32,96,256,512) if t<=age} and g['trace']['0']['gain_rms']==.5
        for row in g['trace'].values():
            assert set(row)=={'gain_rms','head_radius','logits_rms'} and all(math.isfinite(v) and v>0 for v in row.values())
        if age==256: pre=g
        else:
            for key in ('trace','runs'): assert all(g[key][t]==v for t,v in pre[key].items())
            assert g['seconds']>pre['seconds']
        for obj in (aligned,half,g):
            assert obj['seed']==seed and obj['dev_events']==0
            pp=obj['runs'][str(age)]; assert set(pp)==set(panels)
            for panel,bb in pp.items():
                assert set(bb)=={'arg_bits','other_bits'}
                for k,v in bb.items():
                    assert len(v)==panels[panel][0] and all(math.isfinite(b) and b>0 for b in v)
                    records[age,seed,obj['arm'],panel,k]=np.array(v)
    print(f'Seed {seed}: age, RMS(final gain), Frobenius(head), RMS(raw logits on fixed seed-specific 2x160 fit probe)')
    for age,row in g['trace'].items(): print(f"  {age:>3} {row['gain_rms']:.7f} {row['head_radius']:.7f} {row['logits_rms']:.7f}")
print('Matched pinned archives, 184 zero-age sums, every per-repo denominator and both schedule halves.')
print('panel age seed bucket aligned half gain gain-aligned gain-half W/T/L vs aligned, vs half')
for age in ages:
    for panel,(n,den) in panels.items():
        for k,idx in [('arg_bits',0),('other_bits',2)]:
            for seeds in [(46211,), (46212,), SEEDS]:
                ar,ha,ga=[np.sum([records[age,s,arm,panel,k] for s in seeds],axis=0) for arm in labels]
                div=den[idx]*len(seeds); d=ga-ar; dh=ga-ha
                wtl=lambda x:'/'.join(str(np.sum(cond)) for cond in (x<0,x==0,x>0))
                print(panel,age,'pooled' if len(seeds)>1 else seeds[0],k,*(f'{x.sum()/div:.7f}' for x in (ar,ha,ga)),*(f'{x.sum()/div:+.7f}' for x in (d,dh)),wtl(d),wtl(dh))
                if (age,panel,k,seeds)==(512,'transfer','arg_bits',SEEDS):
                    # Same descriptive paired-repository bootstrap as head51246; both seeds stay together.
                    ix=np.random.default_rng(51246).integers(0,n,(20000,n)); nb=np.array(counts[panel])[:,idx]
                    q=np.quantile(d[ix].sum(1)/(len(seeds)*nb[ix].sum(1)),[.025,.975])
                    print(f'Primary descriptive paired-repository 95% interval: [{q[0]:+.7f}, {q[1]:+.7f}]')
