"""Validate published aggregates without opening a checkpoint or corpus."""
import hashlib
import json
import math
from pathlib import Path
import sys

assert not sys.flags.optimize
out=Path(__file__).resolve().parent
reference=Path('/workspace/residual-calibration46/results.json')
r=json.loads((out/'results.json').read_bytes()); base=json.loads(reference.read_bytes())
sha=lambda p: hashlib.sha256(p.read_bytes()).hexdigest()
assert sha(reference)==r['reference_sha256']=='d60a38189c388091e82daf20f734db7d04d75e1476660b305c506413748d6538'
assert sha(out/'experiment.py')==r['experiment_sha256']
assert all(r[k]==base[k] for k in ('fit','check')) and set(r['models'])==set(base['models'])
repos=r['repos']; strata=r['check']['counts']; den=dict(strata,**repos)
assert list(repos)==[f'repo_{i}' for i in base['check_indices']]
assert all(sum(v[k] for v in repos.values())==n for k,n in strata['total'].items())
A='arg_bits_per_literal_byte'; N='nonarg_bits_per_token'; names=('raw','temp','residual','temp_refit_residual')
for seed,model in r['models'].items():
    s=model['scores']; assert set(s)==set(den)
    assert model['checkpoint_sha256']==base['models'][seed]['checkpoint_sha256'] and model['exact_replay']
    for k in den:
        assert set(s[k])==set(names)
        for arm,values in s[k].items():
            a,n,t=[values[f] for f in ('arg_bits','nonarg_bits','all_bits')]
            assert abs(a+n-t)<1e-7 and values[N]==n/den[k]['nonarg_tokens']
            assert values[A]==(a/den[k]['arg_bytes'] if den[k]['arg_bytes'] else None)
            if k in strata and arm in ('raw','residual'): assert values==base['models'][seed]['scores'][k][arm]
    for arm in names:
        for f in ('arg_bits','nonarg_bits','all_bits'):
            for group in (repos,('arg_present','arg_absent')):
                assert abs(s['total'][arm][f]-sum(s[k][arm][f] for k in group))<1e-7
    fit=model['fit']; beta=fit['beta']; assert beta*fit['temperature']==1. or math.isclose(beta*fit['temperature'],1.)
    assert fit['fit_arg_nats_temp']<=fit['fit_arg_nats_raw']+1e-12
    lo,hi=r['inverse_temperature_bounds']; g=fit['fit_mean_derivative']
    assert lo<=beta<=hi and (abs(g)<1e-7 or beta==lo and g>=0 or beta==hi and g<=0)
    print(f"{seed}, beta={beta:.7f}, T={1/beta:.7f}")
    for arm in names:
        v=s['total'][arm]; print(f"  {arm:20s} {v[A]:.6f} {v[N]:.6f}")
    for k in ['total',*repos]:
        v=s[k]; print(k, 'temp-raw / refit-temp (arg, other):',
            ' '.join(f'{v[u][f]-v[w][f]:+.5f}' for u,w in [('temp','raw'),('temp_refit_residual','temp')] for f in (A,N)))
print('Exact replay and aggregate checks passed.')
