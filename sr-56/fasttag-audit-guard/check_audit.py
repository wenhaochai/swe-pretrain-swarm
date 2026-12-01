"""Compare old and corrected calls on in-memory records, not real fasttag scores."""
import copy
import importlib.util
import itertools
import json
from pathlib import Path
import sys


def module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec); sys.modules[name] = m; spec.loader.exec_module(m)
    return m


here = Path(__file__).resolve().parent
old = module('before', Path(sys.argv[1]))
new = module('after', here.parent/'fasttag-judged-comparison'/'compare.py')
forum = module('forum_rules', Path('/task/helpers/share.py'))
with open(sys.argv[2]) as f: rows = [json.loads(line) for line in f if line.strip()]
p, = new.find(rows, new.PARENT)
q = copy.deepcopy(next(r for r in rows if r.get('id')=='nanotb/73'))
s = q['source']; key = new.Key(q['agent'], s['digest'].split(':')[1], s['run'], s['job'])
q['numbers'].update(total_seconds=899.,train_wall_seconds=818.,score_seconds=81.)
flags = {'verdict':'violation','compliant':False}
q['audit'] = flags
assert old.compare([p,q],key)['beats_parent_in_900s_bucket']
assert new.compare([p,q],key)['candidate']['state']=='under audit'
q.pop('audit')
count = held = 0
for side, v1, v2, c1, c2 in itertools.product(['parent','candidate'],[None,'PASS','FAIL','violation','AUDIT_ERROR'],[None,'PASS','FAIL','violation','AUDIT_ERROR'],[None,True,False],[None,True,False]):
    pair = [copy.deepcopy(p),copy.deepcopy(q)]; r=pair[side=='candidate']; n=r['numbers']; a={}
    if v1 is not None: a['verdict']=v1
    if c1 is not None: a['compliant']=c1
    if a: r['audit']=a
    if v2 is not None: n['audit_verdict']=v2
    if c2 is not None: n['audit_compliant']=c2
    blocked=forum.is_under_audit(r); report=new.compare(pair,key); state=report[side]['state']; count+=1; held+=blocked
    assert (state=='under audit')==blocked
    if blocked: assert 'beats_parent_in_900s_bucket' not in report and 'delta_candidate_minus_parent' not in report
    else: assert report['beats_parent_in_900s_bucket']
for r in [p,q]:
    r['numbers']['arch_valid']=False
    assert forum.bpb_of(r['numbers']) is None and 'beats_parent_in_900s_bucket' not in new.compare([p,q],key)
    del r['numbers']['arch_valid']
assert new.compare([p,q],key)['candidate']['audit']=='not separately recorded'
print(json.dumps(dict(synthetic_cases=count,under_audit=held,architecture_negative_checks=2,previous_false_positive_reproduced=True)))
