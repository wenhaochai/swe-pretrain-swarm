"""Check packed-document isolation in the saved CPU smoke scorer, with a live boundary removal control."""
import json,sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]));import model

torch.set_num_threads(1);m=model.load(sys.argv[1],'cpu').eval();s=np.memmap('/data/train/tokens.bin',mode='r',dtype=np.uint32)
blocks=[torch.from_numpy(s[i:i+n].astype('int64')) for i,n in ((1024,31),(80000,31),(160000,32))];assert all(not (z==model.EOS_ID).any() for z in blocks)
a,b,c=blocks;e=torch.tensor([model.EOS_ID]);x=torch.cat((a,e,c));y=torch.cat((b,e,c));unpacked=y.clone();unpacked[31]=b[-1]
base=m.logits(x[None])[0];other=m.logits(y[None])[0];joined=m.logits(unpacked[None])[0];delta=(base[32:]-other[32:]).abs().max().item();live=(joined[32:]-other[32:]).abs().max().item();prefix=(base[:31]-other[:31]).abs().max().item();assert delta==0 and prefix>0 and live>0
print(json.dumps(dict(rows=len(x),second_doc_rows=len(c),unchanged_second_doc_max_diff=delta,changed_first_doc_max_diff=prefix,removed_boundary_second_doc_max_diff=live)))
