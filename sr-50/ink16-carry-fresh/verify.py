"""Independent check from released metadata; no model weights or raw data required.
python3 -I verify.py   (run after all four endpoints and scores exist)
"""
import json, math, statistics
from pathlib import Path
from decimal import Decimal as F
D=Path(__file__).resolve().parent
rd=lambda name:json.loads((D/name).read_text(),parse_float=F)
sp=rd('split.json');res=rd('results.json');assert sp['prior_used'] and set(sp['prior_used'])<=set(sp['excluded'])
C,E=map(set,(sp['fresh_repo_ids']['C'],sp['fresh_repo_ids']['D']));assert not (C&E or (C|E)&set(sp['excluded']))
rows=res['cells'];assert len(rows)==8
close=lambda a,b:abs(a-b)<F('1e-10')
for s in (51971,51973):
    fit=[rd(f'fit-{s}-{a}.json') for a in ('reset','carry')];scores=[rd(f'score-{s}-{a}.json') for a in ('reset','carry')]
    assert all(fit[0][k]==fit[1][k] for k in ('init_sha','rng_sha','optimizer_init_sha','optimizer_source_sha','stream_sha','train_rows','train_arg_tokens','cfg_sha','params','cache_sha','source_sha','torch_version'))
    assert fit[0]['updates']==fit[1]['updates']==len(fit[0]['train_rows'])==96
    for f,sc in zip(fit,scores):assert sc['checkpoint_sha']==f['checkpoint_sha'] and sc['held_sha']==sp['held_sha'] and sc['source_sha']==f['source_sha']
    for tag in 'CD':
        prov=[r for r in sp['rows'] if r['panel']==tag];assert len(prov)==24 and {r['repo'] for r in prov}==set(sp['fresh_repo_ids'][tag]);assert len({(r['repo'],r['session'],*r['span']) for r in prov})==24
        assert max(sum(p['repo']==r['repo'] for p in prov) for r in prov)<=2
        b=sum(p['arg_bytes'] for p in prov); nt=sum(p['arg_tokens'] for p in prov)
        for t in (32,96):
            (row,)= [r for r in rows if (r['seed'],r['panel'],r['step'])==(s,tag,t)];assert row['arg_bytes']==b and row['arg_tokens']==nt
            tot=[]
            for arm,sc in zip(('reset','carry'),scores):
                (cell,)=[c for c in sc['cells'] if (c['step'],c['panel'])==(t,tag)];assert cell['arg_bytes']==b and cell['arg_tokens']==nt and len(cell['window_bits'])==24
                bits=sum(cell['window_bits']);assert close(bits,row[arm+'_bits']) and close(bits/b,row[arm+'_bpb']);tot.append(bits)
            assert close((tot[1]-tot[0])/b,row['delta'])
for t in (32,96):
    ds=[r['delta'] for r in rows if r['step']==t];assert len(ds)==4 and close(statistics.mean(ds),res['summary'][str(t)]['equal_cell_mean']) and sum(x<0 for x in ds)==res['summary'][str(t)]['negative']
assert res['primary_gate']==(res['summary']['96']['negative']==4)
print('PASS: disjoint repo keys, paired initializations/streams, local checkpoint receipts, all 384 window bit sums, eight cell deltas and primary gate.')
