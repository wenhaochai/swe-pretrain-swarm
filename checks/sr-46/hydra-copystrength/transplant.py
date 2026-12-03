"""A model-only BPB inequality for copy mixtures calibrated from short-context diagnostics."""
import json,math
from pathlib import Path
root=Path(__file__).resolve().parent;sample=json.loads(Path('/workspace/hydra-copyspan46/results.json').read_bytes());docs=sample['docs'];B=sum(d['arg_bytes'] for d in docs);M={k:sum(d['by_order']['32768-arg'][k][0]-d['by_order']['32768-arg'][k][1] for d in docs) for k in ('2','4','8')};assert B==134943 and sum(M.values())==7203
for seed in (46211,46212):
    r=json.loads((root/f'{seed}.json').read_bytes()); assert set(r['fits'])=={'96','256'}
    for age,cf in r['fits'].items():
        for name,ww in [('single',{k:cf['0'] for k in M}),('per_order',{k:cf[k] for k in M})]:
            f=sum(n*(-math.log2(1-ww[k])) for k,n in M.items())/B
            # Algebra only: same literal 12 docs and copy choices, no new LM evaluation.
            print(seed,age,name,'if transplanted, 32K-panel arg BPB floor:',round(f,7))
