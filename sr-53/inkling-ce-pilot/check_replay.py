"""Verify two completed --cpu-smoke outputs: mixed, reference-only."""
import json,sys
from pathlib import Path
import torch

torch.set_num_threads(1)
a,b=map(Path,sys.argv[1:]); traces=[json.loads((p/'ce_timing.json').read_text()) for p in (a,b)]
labels=['reference','indexed']+['reference']*4+['indexed']*8+['reference']*4
for trace in traces:
    assert trace['complete_cycles']==1 and [r['arm'] for r in trace['steps']]==labels
losses=[[r['loss'] for r in trace['steps']] for trace in traces];assert losses[0]==losses[1]
x,y=[torch.load(p/'model.pt',map_location='cpu',weights_only=True) for p in (a,b)];assert x.keys()==y.keys() and all(torch.equal(x[k],y[k]) for k in x)
print('losses',losses[0][0],losses[0][-1],'identical tensors',len(x),'elements',sum(p.numel() for p in x.values()),'mixed/control speeds',[tr['steps_per_second'] for tr in traces])
