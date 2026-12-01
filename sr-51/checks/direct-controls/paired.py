import sys,json,math,os
from pathlib import Path
import numpy as np
assert sys.flags.isolated and os.getcwd()=='/' and len(os.sched_getaffinity(0))==1
d=Path(sys.argv[1]); sets=[]
for s in (17,29):
    v=json.loads(next(x for x in (d/f'seed{s}.log').read_text().splitlines() if x.startswith('RESULT '))[7:]); sets.append(np.array(v['rows'])); print('seconds',s,v['seconds'],v['total'])
assert np.array_equal(sets[0][:,:2],sets[1][:,:2]); idx=np.random.default_rng(51176).integers(16,size=(20000,16)); print('order: raw global conditional nested; contrast <0 favors first')
for label,a in zip(('17','29','fixed-seed mean'),[*sets,np.mean(sets,axis=0)]):
    b=a[:,1]*math.log(2); cost=a[:,6:]; print(label,'exposure',a[:,:5].sum(0),'bpb',cost.sum(0)/b.sum(),'trunk',a[:,5].sum()/b.sum())
    for i,j in [(1,0),(2,0),(3,0),(2,1),(3,1),(3,2)]:
        diff=cost[:,i]-cost[:,j]; ci=np.quantile(diff[idx].sum(1)/b[idx].sum(1),[.025,.975]); print(i,j, 'delta,95%,W/T/L',diff.sum()/b.sum(),ci,np.array([(diff<0).sum(),(diff==0).sum(),(diff>0).sum()]))
