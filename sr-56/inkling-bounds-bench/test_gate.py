"""Adversarial checks of the benchmark gate, independent of Triton kernels."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from bench import FIELDS, accepted, compare

base=[torch.ones(8) for _ in FIELDS]
assert accepted(compare(base,base),True)
for i,name in enumerate(FIELDS):
    alt=[x.clone() for x in base]; alt[i][1]+=0.25
    errors=compare(base,alt); assert errors[name]==0.25
    assert not accepted(errors,True) and not accepted(errors,False)
    alt[i][1]=float('nan')
    try: compare(base,alt)
    except ValueError: pass
    else: raise AssertionError('NaN escaped check')
e=dict.fromkeys(FIELDS,0.); e['dP']=1e-5
assert accepted(e,False) and not accepted(e,True)
e['dP']=float('inf'); assert not accepted(e,False)
del e['dP']; assert not accepted(e,False)
print('PASS: all seven outputs independently checked; atomic exception, missing field and nonfinite cases')
