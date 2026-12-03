"""Separate changes in repo weights, tool-argument token density and bits/token exactly."""
import hashlib
import itertools
import json
import sys
from pathlib import Path

import numpy as np

assert sys.flags.isolated and not sys.flags.optimize
W=Path('/workspace/hydra-gainwhole46'); C=Path('/workspace/hydra-gainfresh46')
def read(p,h):
    b=p.read_bytes();assert hashlib.sha256(b).hexdigest()==h;return json.loads(b)
sel=read(W/'selection.json','0ab292aaf94d01db286fd1c0b5b02123087b41253a4162113cc38620bed72931'); c=np.asarray(sel['counts']['fresh']); den=sel['whole_den'];w=np.asarray([den['arg_bytes'],den['arg_targets'],den['other_targets']]).T
pins=[('a14a8e5711e4bfa2853bd24996caf4bcbb839a6d13895c0eeaf04439de6b93eb','160d4fe154bf254140dcdaa6187c9a94d15573c0eca6f87a06551b5fba7cf67c','f118724d9d096ea1660681d1f58ea9d8629a677f2c0c2e9489beb2122cd4732e','eca21dfbbac9aa712c05de9bd34f298e13b6026dcb1bed78412ba361c3efe70d'),('37338422c9722dd786015fc76aadde2163ef1b949f01ca280527803d4426dec9','ac204306239f91359da2ab886ddfac3390bf372e231c60c8eac297384c962f27','c3eaaf17f35b2c5d6af0cc543019bfe07f17ef165398eb9c628429ce2e2d7fce','19d19aa7de460627bffee2ff38e5cc0809a16e19ac6e9bac97c7c8fdc3a07352')]
# For each coverage, argument BPB difference is a dot product of three positive/signed factors.
factors=[]
for j,rows in enumerate([c,w]):
    bits=[]
    for (arm,seed),h in zip(itertools.product(('gainlr','standard'),(46211,46212)),pins[j],strict=True):
        if j: score=read(W/f'{arm}.{seed}.whole.json',h)['scores']
        else: score=read(C/f'{arm}.{seed}.age256.json',h)['scores']['fresh']
        bits.append(score['arg_bits'])
    b=np.array(bits).reshape(2,2,32);d=(b[0]-b[1]).mean(axis=0); n,t=rows[:,:2].T;factors.append((n/n.sum(),t/n,d/t)); assert np.isclose(np.prod(factors[-1],axis=0).sum(),d.sum()/n.sum(),rtol=0,atol=1e-14)
    print(('whole' if j else 'crop'),'targets/byte',t.sum()/n.sum(),'gainLR-standard bits/arg target',d.sum()/t.sum())

def eval_at(state):return np.prod([factors[v][k] for k,v in enumerate(state)],axis=0).sum()
# Average contributions across all six replacement orders (avoid conditioning the answer on an arbitrary order).
total=np.zeros(3)
for order in itertools.permutations(range(3)):
    st=[0,0,0]; start=prev=eval_at(st); accum=0
    for k in order:
        st[k]=1; after=eval_at(st);total[k]+=(after-prev)/6;accum+=after-prev;prev=after
    assert np.isclose(accum,eval_at([1,1,1])-start,rtol=0,atol=1e-14)
shift=eval_at([1,1,1])-eval_at([0,0,0]);assert np.isclose(total.sum(),shift,rtol=0,atol=1e-14)
print('mean contributions (repo byte weights, argument targets/byte, within-repo bits/arg-target contrast):',*(f'{v:+.9f}' for v in total),'sum',f'{shift:+.9f}')
print('put crop loss contrast under whole weights AND whole target densities:',f'{eval_at([1,1,0]):+.9f}')
for metric,k in [('crop',0),('whole',1)]:
    f=factors[k];print(metric,'per-repo negative / positive argument contrasts',sum(f[2]<0),sum(f[2]>0))
print('repo signs crop -> whole (gain wins both, win to loss, loss to win, loses both):',*[int(((factors[0][2]*a>0)&(factors[1][2]*b>0)).sum()) for a,b in [(-1,-1),(-1,1),(1,-1),(1,1)]])
