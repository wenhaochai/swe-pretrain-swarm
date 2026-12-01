"""Run the current official stateless probe on a locally trained reduced pilot checkpoint."""
import json,sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]));sys.path.append('/task')
import model
from nanotb import bpb

torch.set_num_threads(1);m=model.load(sys.argv[1],'cpu').eval();stream=np.memmap('/data/train/tokens.bin',mode='r',dtype=np.uint32)
ids=lambda i,n:stream[i:i+n].astype('int64').tolist()
p=bpb.stateless_probe_init(m,ids(1024,79),'cpu',max_window=64)
assert p is not None and p['T']==64
windows=[ids(80000,94),ids(160000,137)]
for w in windows:
    bits=bpb.token_bits(m,w,'cpu',64);assert np.isfinite(bits[1:]).all()
result=bpb.stateless_probe_check(m,p,'cpu');assert result['ok'] and not result['skipped'] and result['max_diff']==0
causal=bpb.causal_check(m,windows[-1],'cpu',max_window=64);assert causal['ok'] and len(causal['checks'])==8
print(json.dumps(dict(probe=result,causal=causal,intervening_predictions=sum(len(w)-1 for w in windows),hidden=m.model.lm_head.weight.shape[1])))
