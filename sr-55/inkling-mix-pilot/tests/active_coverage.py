"""How many embedding rows would a sparse reduction need on the pilot's input schedule?"""
import json,sys
import numpy as np

tokens=np.memmap(sys.argv[1],mode='r',dtype=np.uint32);rng=np.random.default_rng(0);rows=[]
for step in range(130):
    i=int(rng.integers(len(tokens)-16384+1));ids=tokens[i:i+16384].reshape(8,2048)
    if step>=2:rows.append([len(np.unique(ids)),max(len(np.unique(x)) for x in ids)])
values=np.array(rows)
print(json.dumps(dict(steps=len(rows),columns=['global_union','max_local'],p0_p50_p100=np.percentile(values,[0,50,100],axis=0).tolist(),dense_rows=128256,width=512,gradient_bytes_per_entry=4)))
