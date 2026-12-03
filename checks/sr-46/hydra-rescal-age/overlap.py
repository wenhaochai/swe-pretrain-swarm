"""Reconstruct fit-window exposure from the two seeded optimizer schedules; no corpus or model."""
import hashlib,json
from pathlib import Path
import numpy as np
root=Path(__file__).resolve().parent
for seed in (46211,46212):
    r=json.loads((root/f'seed{seed}.json').read_text());n=r['fit_windows'];cal=np.sort(np.random.default_rng(9327).choice(n,size=128,replace=False));assert hashlib.sha256(cal.astype('<i8').tobytes()).hexdigest()==r['cal_sha256']
    draw=np.random.default_rng(seed).integers(0,n,size=(256,2));
    for st in (32,96,256):
        u=set(draw[:st].flatten().tolist()); aset=set(cal.tolist());print(seed,st,'distinct optimizer windows',len(u),'of',n,'; calibration windows seen',len(uset:=u&aset),'of 128; repeated draw count on calibration',int(np.isin(draw[:st],cal).sum()))
