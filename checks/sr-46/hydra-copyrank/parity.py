"""Independent oracle and future/EOS perturbations, including the representable bounds."""
import itertools,hashlib
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent;exec((root/'rank.py').read_text());src=Path('/workspace/hydra-causalcopy46/lookup.py');assert hashlib.sha256(src.read_bytes()).hexdigest()=='bd061f536f1665c2c7818b350e315304129aae9eacfd69dc97c3d98c03285eb1';exec(src.read_text());rng=np.random.default_rng(46);eos=65534;cnt=0
for n in range(9):
    for row in itertools.product((0,65535,eos),repeat=n):
        assert ranked(row,eos).tolist()==lookup(row,eos)[0];cnt+=1
for n in (11,256,1025,32768):
    row=rng.choice([0,65535,3,4,5,eos],size=n);a=ranked(row,eos);assert np.array_equal(a,lookup(row,eos)[0]);cut=n//2;changed=row.copy();changed[cut:]=65535;assert np.array_equal(a[:cut],ranked(changed,eos)[:cut]);assert np.array_equal(a[:cut],ranked(row[:cut],eos));row[cut]=eos;assert np.array_equal(ranked(row,eos)[cut+1:],ranked(row[cut+1:],eos))
print(cnt,'exhaustive rows; four boundary/random sizes including full window passed')
