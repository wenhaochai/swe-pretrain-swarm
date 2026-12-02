"""Validate routing for both orders, all-parent, partial cycles and truncated tails."""
import json
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from summary import summary

fixture = [dict(window=w,max_rank_ms=[[1.000123456789,1.010123456789,0.910123456789]]*6,ratios={}) for w in (0,1024)]
for reverse in (False,True):
    for control in (False,True):
        slots = (['zero','tail']+(['zero']*4+['tail']*8+['zero']*4)*250)
        if reverse: slots = ['tail' if s=='zero' else 'zero' for s in slots]
        rows = [dict(step=i,slot=s,route='zero' if control else s,dkv_warps=4,step_s=1.0+i%2,crop_step_s=3.,loss=9.) for i,s in enumerate(slots)]
        for n in (0,1,2,17,18,19,33,34,3999):
            rec=summary(rows[:n],fixture,reverse,control);c=max(0,n-2)//16;assert (rec['complete_cycles'],rec['excluded'])==(c,n-16*c)
            assert rec['seconds']=={k:{s:sum(x[k] for x in rows[2:2+c*16] if x['slot']==s) for s in ('zero','tail')} for k in ('step_s','crop_step_s')}
            stream='\n'.join(map(json.dumps,[*rows[:n],rec]));assert json.loads(stream[-12000:].splitlines()[-1])==rec
for k,v in [('step',19),('route','tail'),('dkv_warps',8),('step_s',0.),('loss',float('nan')),('crop_step_s',float('inf'))]:
    row=dict(step=0,slot='zero',route='zero',dkv_warps=4,step_s=1.,crop_step_s=1.,loss=2.)
    try: summary([dict(row,**{k:v})],None)
    except ValueError: pass
    else: raise AssertionError(k)
for gates in ([],fixture[:1],fixture[::-1],[fixture[0],dict(window=1024,max_rank_ms=[[1.,1.,float('nan')]]*6)]):
    try: summary([],gates)
    except ValueError: pass
    else: raise AssertionError(gates)
print('passed 36 schedule/tail cases and 10 invalid inputs')
if len(sys.argv)>1:
    import torch
    torch.set_num_threads(1)
    old,new,log=map(Path,sys.argv[1:]);rec=json.loads(log.read_text().splitlines()[-1]);assert rec['gate'] is None
    def read(p):return json.loads((p/'drel_timing.json').read_text())['steps']
    a,b=read(old),read(new);assert len(a)==len(b)==18 and [r['loss'] for r in a]==[r['loss'] for r in b] and rec==summary(b,None)
    sa,sb=[torch.load(p/'model.pt',weights_only=True) for p in (old,new)];assert sa.keys()==sb.keys() and all(torch.equal(v,sb[k]) for k,v in sa.items())
    print('matched 18 losses,',len(sa),'checkpoint tensors; final report verified')
