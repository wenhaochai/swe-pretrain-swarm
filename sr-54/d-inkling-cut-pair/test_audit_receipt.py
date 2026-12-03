import copy
import importlib.util
import json
from pathlib import Path

spec=importlib.util.spec_from_file_location('audit',Path(__file__).with_name('audit_receipt.py'))
m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
row='[cut_pair] stage=3 idx=10 arm=B prefix=2 ms=999.000 gib=50.000'
stage={'prefix':2,'cycles':1,'steps':16,'median_ms':{'A':1000,'B':999},'peak_gib':{'A':61,'B':50}}
summary={'pairs':{'3':stage},'probes':[[32768,16,2,{'A':61,'B':50}]],'vjp_rel_l2':[0]*7}

def receipt(s):
    tail=row+'\n[cut_summary] '+json.dumps(s)+'\n[done]'
    return {'job':1,'returned':{'submission_sha256':m.DIGEST,'train_log_tail':tail,'log_tail':tail}}

def reject(r):
    try: m.audit(r)
    except ValueError: return
    raise AssertionError('invalid receipt accepted')

r=receipt(summary); a=m.audit(r); assert a['visible_rows']==1 and a['stages']['3']['A_minus_B_gib']==11
assert a['stages']['3']['B_minus_A_ms']==-1 and a['vjp_max']==0
r['returned']['log_tail']=row.replace('999.000','998.000'); reject(r)
r['returned']['train_log_tail']=row+'\n[cut_summary] {'; r['returned']['log_tail']=''; a=m.audit(r)
assert not a['has_full_summary'] and a['vjp_max'] is None and not a['stages']
for field in ('digest','gate','memory','prefix'):
    s=copy.deepcopy(summary)
    if field=='gate': s['vjp_rel_l2'][6]=.00301
    if field=='memory': s['probes'][0][3]['A']=62.001
    if field=='prefix': s['pairs']['3']['prefix']=6
    r=receipt(s)
    if field=='digest': r['returned']['submission_sha256']='wrong'
    reject(r)
print('Passed: tail deduplication, clipped summary, digest, gate and common-prefix checks.')
