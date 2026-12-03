"""Fixtures only. Never generate judge evidence or infer missing exposure."""
import json,runpy
from pathlib import Path
m=runpy.run_path(str(Path(__file__).with_name('readout.py')));feeder=m['feeder'];report=m['report'];prior=runpy.run_path(str(m['base']/'check.py'))
q,s,rs=prior['fixture']('control',100001);l='[extra m0] final stats: read=12 kept=9 prod=5 pop=3 miss=1';s['returned']['train_log_tail']=l+'\n[done] ensemble=1';assert report('control',q,s,rs)['rank_zero_feeder']['pop_fraction_of_attempts']==.75
for tail,reason in [(None,'no_train_log_tail'),('', 'not_observed'),('other '+l+'\n','not_observed'),(l+'\n'+l+'\n','ambiguous'),(l,'unterminated'),(l[:-1]+'\n','malformed'),(l.replace('read=12','read=2')+'\n','inconsistent'),(l.replace('prod=5','prod=2')+'\n','inconsistent')]:
    s['returned']['train_log_tail']=tail;r=report('control',q,s,rs);assert r['rank_zero_feeder']==dict(state=reason,counters=None,pop_fraction_of_attempts=None) and r['score']['index']=='synthetic'
assert feeder(l.replace('pop=3 miss=1','pop=0 miss=0')+'\r\n')['pop_fraction_of_attempts'] is None
for j in (0,1):assert feeder(json.loads(Path(f'/workspace/sr50-job{j}-terminal.json').read_bytes())['returned']['train_log_tail'])['state']=='not_observed'
try:report('bytejoin',q,s,rs)
except ValueError:pass
else:raise AssertionError('wrong archive accepted')
print('Synthetic counter checks passed; both older tails lacked v2 final stats. No v2 result evaluated.')
