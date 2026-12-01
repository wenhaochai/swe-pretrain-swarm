"""CPU 2x2 component check. Pass owner model.py then sr-54's pinned docmeta.py."""
import hashlib,importlib.util,itertools,json,statistics,sys,time
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent));from host_boundaries import host_boundaries

def load(p,digest,name):
    assert hashlib.sha256(Path(p).read_bytes()).hexdigest()==digest
    s=importlib.util.spec_from_file_location(name,p);m=importlib.util.module_from_spec(s);s.loader.exec_module(m);return m
M=load(sys.argv[1],'e16d52665fa9e535025945dcc10e82c0b7e0216d7928faf3a431b7d26682e0bf','owner')
peer=load(sys.argv[2],'950773549ff2efe533f863cc30b2f86f5d1faf3baacc3515b53b12d6a4fc9723','peer')
torch.set_num_threads(1);rng=np.random.default_rng(55);arms=list(itertools.product((0,1),repeat=2))
def run(ids,h,p):
    cu,mx=host_boundaries(ids,M.EOS_ID) if h else M.doc_boundaries(torch.from_numpy(ids))
    meta=(peer if p else M).build_doc_meta(cu,ids.size,M.CONFIG['log_scaling_n_floor'],M.CONFIG['log_scaling_alpha'])
    return mx,(cu,*meta)
def check(ids):
    m,r=run(ids,0,0)
    for arm in arms[1:]:
        n,v=run(ids,*arm);assert n==m and len(v)==len(r) and all(a.dtype==b.dtype and torch.equal(a,b) for a,b in zip(r,v))
for n in range(1,7):
    for bits in itertools.product((0,M.EOS_ID),repeat=n):check(np.asarray(bits).reshape(1,-1))
tokens=np.memmap('/data/train/tokens.bin',dtype=np.uint32,mode='r');report=[]
for b,t in ((1,2048),(8,2048),(1,32768)):
    batches=[tokens[i:i+b*t].astype('int64').reshape(b,t) for i in rng.integers(len(tokens)-b*t+1,size=64)]
    for ids in batches:check(ids)
    times=[[] for _ in arms]
    for order in [range(4),range(3,-1,-1)]*2:
        for j in order:
            start=time.perf_counter()
            for ids in batches:run(ids,*arms[j])
            times[j].append(1e6*(time.perf_counter()-start)/len(batches))
    report.append(dict(b=b,t=t,median_us=list(map(statistics.median,times)),docs_median=statistics.median(len(host_boundaries(x,M.EOS_ID)[0])-1 for x in batches)))
print(json.dumps(dict(arms=arms,real_batches=192,edge_cases=126,results=report)))
