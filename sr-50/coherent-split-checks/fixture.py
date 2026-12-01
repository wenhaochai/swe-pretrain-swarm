"""Create the reduced CPU pilot's train-only fixture in a new directory."""
import argparse
from pathlib import Path
import numpy as np

p = argparse.ArgumentParser(description=__doc__)
p.add_argument('out',type=Path)
a=p.parse_args(); a.out.mkdir(exist_ok=False); (a.out/'train').mkdir()
(a.out/'tokenizer').symlink_to('/data/tokenizer'); (a.out/'tokenizer.json').symlink_to('/data/tokenizer/tokenizer.json')
off = np.load('/data/train/offsets.npy')[:192]
data = np.memmap('/data/train/tokens.bin',mode='r',dtype=np.uint32)
rows=[]; pos=0
with (a.out/'train/tokens.bin').open('wb') as f:
    for lo,hi in off:
        x=data[max(lo,hi-4096):hi]; x.tofile(f)
        rows.append([pos,pos+len(x)]); pos+=len(x)
np.save(a.out/'train/offsets.npy',np.array(rows))
