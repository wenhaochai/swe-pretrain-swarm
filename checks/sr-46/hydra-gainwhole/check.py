"""Verify saved whole-session aggregates against all crop replays. No training."""
import hashlib
import json
import math
import sys
from pathlib import Path
import numpy as np

D=Path(__file__).resolve().parent
OLD=D.parent/'hydra-gainfresh46'
REF=D.parent/'hydra-gatefresh-resume46/46211.json'
SEEDS=(46211,46212)
ARMS=('gainlr','standard')
SHA256=('a14a8e5711e4bfa2853bd24996caf4bcbb839a6d13895c0eeaf04439de6b93eb','160d4fe154bf254140dcdaa6187c9a94d15573c0eca6f87a06551b5fba7cf67c','f118724d9d096ea1660681d1f58ea9d8629a677f2c0c2e9489beb2122cd4732e','eca21dfbbac9aa712c05de9bd34f298e13b6026dcb1bed78412ba361c3efe70d')
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def obj(p,h=None):
    if h:assert sha(p)==h,p
    return json.loads(p.read_bytes())

def verify():
    assert sys.flags.isolated and not sys.flags.optimize
    for name,h in [('plan.json','fb2ef2c6cf0742f76c461478d1573a9cd85a8a7d6c39b2514ba8a8dbdb0e62b3'),('run.py','560d688ed8f8f0716c50aa3e0cf910e5a1e9519198ebaadfb3757eb5de7e2b7d'),('cohort.py','8bcb2decba8817dd1bf1c94b419dde336ab05bc3bb9a08528a116034e2ac83af')]:assert sha(D/name)==h
    sel=obj(D/'selection.json'); ref=obj(OLD/'selection.json','215522d24cc777a5b5bab1fd5c3d26b2d9f8071f142e9de027a82d1049391584'); assert all(sel[k]==ref[k] for k in ('audit','counts')) and sel['plan']==sha(D/'plan.json') and sel['cohort']==sha(D/'cohort.py')
    den=obj(REF,'c6b409a13583316df572c043a8247c49acd4d7591a48409d5a74495befd4063b')['denominators']; assert sel['whole_den']==den
    assert [sum(den[k]) for k in ('arg_bytes','arg_targets','other_targets','blocks')]==[602528,280989,2129465,2371]
    crop={}; whole={}
    for a,arm in enumerate(ARMS):
        for i,seed in enumerate(SEEDS):
            prefix=f'{arm}.{seed}'; h=SHA256[2*a+i]
            for age in (0,32,96,256):
                file=f'{prefix}.age{age}.json'; expected=obj(OLD/file,h if age==256 else None); assert obj(D/file)==expected,(prefix,age)
            crop[arm,seed]=expected['scores']['fresh']; w=obj(D/f'{prefix}.whole.json');assert (w['seed'],w['arm'],w['den'],w['age'],w['dev_events'])==(seed,arm,den,256,0);whole[arm,seed]=w['scores'];assert set(w['scores'])=={'arg_bits','other_bits'} and all(len(v)==32 for v in w['scores'].values())
            for j in range(32):
                r=obj(D/f'{prefix}.repo{j}.json'); assert r==dict(i=j,arm=arm,seed=seed,scores={k:v[j] for k,v in w['scores'].items()}) and all(math.isfinite(v) and v>0 for v in r['scores'].values())
    print('Exact historical/crop replays verified, 4 complete evaluations x 32 whole sessions, independent per-session counts and bit sums verified.')
    draws=np.random.default_rng(46246).integers(0,32,(10000,32));rows=np.array(ref['counts']['fresh'])
    for k,dk,col in [('arg_bits','arg_bytes',0),('other_bits','other_targets',2)]:
        shifts=[];cis=[]
        for panel,cells,n in [('crop',crop,rows[:,col]),('whole',whole,np.asarray(den[dk]))]:
            for seeds in [(SEEDS[0],),(SEEDS[1],),SEEDS]:
                bits=np.array([[cells[arm,s][k] for arm in ARMS] for s in seeds]);gain,std=bits.sum(axis=(0,2))/(len(seeds)*n.sum());d=(bits[:,0]-bits[:,1]).mean(axis=0);delta=d.sum()/n.sum();wtl='/'.join(str(int(v.sum())) for v in (d<0,d==0,d>0));print(panel,k,seeds, f'gainLR {gain:.8f} standard {std:.8f} delta {delta:+.8f} W/T/L {wtl}')
                if seeds==SEEDS:
                    boot=d[draws].sum(axis=1)/n[draws].sum(axis=1);cis.append(boot);shifts.append(delta); print('  paired repo 95%:',np.quantile(boot,[.025,.975]))
        print(k,'whole minus crop contrast shift',shifts[1]-shifts[0],'paired repo interval',np.quantile(cis[1]-cis[0],[.025,.975]))
if __name__=='__main__':verify()
