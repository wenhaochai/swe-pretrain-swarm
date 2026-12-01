"""Test guards on a known receipt and in-memory variants; no launch or file edits."""
import copy,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from compare import compare,find,PARENT,OLD,Key,RANKED

if __name__=='__main__':
    with open(sys.argv[1]) as f:rows=[json.loads(x) for x in f if x.strip()]
    p,=find(rows,PARENT);q=next(x for x in rows if x.get('id')=='nanotb/73');s=q['source'];key=Key(q['agent'],s['digest'].split(':')[1],s['run'],s['job']);h=compare(rows,key)
    assert h['candidate_within_900s'] is False and h['beats_parent_in_900s_bucket'] is False and h['delta_candidate_minus_parent'][RANKED]<0 and 'steps' not in h['delta_candidate_minus_parent']; assert h['candidate']['stateless_check']=='not separately recorded'
    assert compare([p,q,q],key)['candidate']['state']=='ambiguous' and compare([p],key)['candidate']['state']=='pending'
    for fld in ('digest','run','job','key','grant'):
        x=copy.deepcopy(q);x['source'][fld]='wrong';assert not find([x],key)
    for fld in ('agent','kind'):
        x=copy.deepcopy(q);x[fld]='wrong';assert not find([x],key)
    for fld in ('ok','roundtrip_check','causal_check','offsets_check','stateless_check','over_budget','killed','total_seconds','score_seconds',RANKED):
        x=copy.deepcopy(q);x['numbers'][fld]= True if fld in ('over_budget','killed') else (float('nan') if fld in ('total_seconds','score_seconds',RANKED) else False)
        result=compare([p,x],key);assert result['candidate']['state']=='invalid' and 'delta_candidate_minus_parent' not in result
    for fld in ('offsets_check','steps'):
        x=copy.deepcopy(p);x['numbers'].pop(fld); assert compare([x,q],key)['parent']['state']==('incomplete' if fld=='offsets_check' else 'comparable')
    x=copy.deepcopy(q);x['files']=[];assert compare([p,x],key)['candidate']['state']=='invalid'
    x=copy.deepcopy(q);x['numbers']['total_seconds']=900.;assert compare([p,x],key)['beats_parent_in_900s_bucket'];x['numbers']['total_seconds']=900.00001;assert not compare([p,x],key)['beats_parent_in_900s_bucket']
    print('Receipt guards passed; auto/73 is a historical negative bucket control, not a fasttag result.')
