"""Pre-outcome composition diagnostic: reweight measured crop deltas, not whole-session losses."""
from pathlib import Path
import hashlib,json,sys
import numpy as np
assert sys.flags.isolated and not sys.flags.optimize
WS=Path('/workspace'); C=WS/'hydra-gainfresh46'
def load(p,h):
    b=p.read_bytes(); assert hashlib.sha256(b).hexdigest()==h;return json.loads(b)
whole=load(WS/'hydra-gatefresh-resume46/46211.json','c6b409a13583316df572c043a8247c49acd4d7591a48409d5a74495befd4063b')['denominators']
sel=load(C/'selection.json','215522d24cc777a5b5bab1fd5c3d26b2d9f8071f142e9de027a82d1049391584'); n=np.array(sel['counts']['fresh']); assert n.shape==(32,3)
# Both cohorts use the fixed acceptance order of gatefresh, not an ordering by score.
refs=iter(('a14a8e5711e4bfa2853bd24996caf4bcbb839a6d13895c0eeaf04439de6b93eb','160d4fe154bf254140dcdaa6187c9a94d15573c0eca6f87a06551b5fba7cf67c','f118724d9d096ea1660681d1f58ea9d8629a677f2c0c2e9489beb2122cd4732e','eca21dfbbac9aa712c05de9bd34f298e13b6026dcb1bed78412ba361c3efe70d'))
ss={arm:[load(C/f'{arm}.{seed}.age256.json',next(refs))['scores']['fresh'] for seed in (46211,46212)] for arm in ('gainlr','standard')}
for k,col,dk in [('arg_bits',0,'arg_bytes'),('other_bits',2,'other_targets')]:
    crop_n=n[:,col]; whole_n=np.array(whole[dk]); assert crop_n.min()>0 and whole_n.min()>0
    rates=np.mean(np.array([s[k] for s in ss['gainlr']])-np.array([s[k] for s in ss['standard']]),axis=0)/crop_n
    cw=crop_n/crop_n.sum();ww=whole_n/whole_n.sum()
    print(k,'actual crop delta / crop delta under whole weights / composition term',*(f'{x:+.8f}' for x in (cw@rates,ww@rates,(ww-cw)@rates)))
    print('  effective number of repos crop/whole (1/sum(weight^2)), max repo shares',*(f'{x:.5f}' for x in (1/(cw@cw),1/(ww@ww),max(cw),max(ww))))
