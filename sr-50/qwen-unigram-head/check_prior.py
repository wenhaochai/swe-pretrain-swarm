"""Local-only check: reconstruct the fixed bias from token IDs on each TRAIN shard."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('data',type=Path); p.add_argument('checkpoint',type=Path)
a=p.parse_args(); sys.path.insert(0,str(Path(__file__).resolve().parent/'recipe'))
from data import SourceDecoder, shard
from codec import CopyTikTok

ck=a.checkpoint; stats=json.loads((ck/'train_stats.json').read_text()); cfg=json.loads((ck/'config.json').read_text())
assert cfg['context']==128, 'only for the reduced CPU experiment'
src=np.memmap(a.data/'train/tokens.bin',mode='r',dtype=np.uint32); offsets=np.load(a.data/'train/offsets.npy'); dec=SourceDecoder(str(a.data/'tokenizer/tokenizer.json')); tok=CopyTikTok.load(str(ck/'tokenizer.json'))
# Use a single concatenated union to independently check rank reduction,
# pseudocount placement and preservation through late checkpoint averaging.
docs=[doc for r in range(stats['world']) for doc in shard(src,offsets,dec,tok,stats['seed'],r,stats['world'],128,32768)]
c=np.bincount(np.concatenate(docs),minlength=cfg['vocab']); target=np.log1p(c.astype(np.float64)); target-=target.mean()
saved=torch.load(ck/'model.pt',weights_only=True,map_location='cpu')['head.bias'].numpy()
np.testing.assert_allclose(saved,target,rtol=0,atol=2e-6)
print(json.dumps(dict(world=stats['world'],tokens=int(c.sum()),max_abs_error=float(np.abs(target-saved).max()))))
