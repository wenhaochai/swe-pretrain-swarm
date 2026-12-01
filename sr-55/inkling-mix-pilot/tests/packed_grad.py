"""Does an objective on document two backpropagate into document-one embedding activations?"""
import json,sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]));import model

torch.set_num_threads(1);net=model.load(sys.argv[1],'cpu').model.eval();s=np.memmap('/data/train/tokens.bin',mode='r',dtype=np.uint32)
a=torch.tensor(s[1024:1055].astype('int64'));b=torch.tensor(s[160000:160032].astype('int64'));assert model.EOS_ID not in a and model.EOS_ID not in b
rows=[]
for boundary in (model.EOS_ID,int(a[-1])):
    ids=torch.cat((a,torch.tensor([boundary]),b));cu,mx=model.doc_boundaries(ids[None]);acts=[]
    hook=net.embed.register_forward_hook(lambda m,args,y:acts.append(y))
    try:h=net.hidden(ids,cu,mx)
    finally:hook.remove()
    g,=torch.autograd.grad(h[32:,0].float().sum(),acts[0]);rows.append(dict(prefix_nonzero=int(g[:32].count_nonzero()),prefix_max=g[:32].abs().max().item(),suffix_nonzero=int(g[32:].count_nonzero())))
assert rows[0]['prefix_nonzero']==0 and rows[1]['prefix_nonzero']>0 and all(r['suffix_nonzero']>0 for r in rows)
print(json.dumps(rows))
