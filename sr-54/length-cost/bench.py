"""CPU pack/schedule comparison, real train source-offset length distribution."""
import importlib.util
from pathlib import Path
import statistics
import sys
import time

import numpy as np

here = Path(__file__).resolve().parent
sys.path[:0] = [str(here/'recipe'), '/task']
import train as alt


def main(parent):
    spec=importlib.util.spec_from_file_location('parent_train',parent/'train.py')
    base=importlib.util.module_from_spec(spec); spec.loader.exec_module(base)
    offs=np.load('/data/train/offsets.npy'); rng=np.random.default_rng(5463); n=len(offs)
    hashes=rng.integers(0,2**63,n,dtype=np.uint64); shards=rng.integers(0,16,n)
    # Use fixed diagnostic selection and shard assignments; no repo names or fitted products stored.
    sampler=base.GoldenEpochResampler(rng.uniform(.6,1.,n),rng.integers(0,500,n),set(),5463)
    layers=[1024,2048,4096,8192,2048,-1]*2
    for t in (1,2048,16384,32768):
        bins=[[],[(0,70,70,0)],[(1,0,t,1)],[(2,2,2+t//2,0),(2,17,17+t//2,0)]]
        for ws in (None,[],[-1],layers,[0,4,8,128,-1]):
            assert base.compute_bin_costs(bins,t,ws).tobytes()==alt.compute_bin_costs(bins,t,ws).tobytes()
    for t,one in [(16384,True),(32768,True),(16384,False),(32768,False)]:
        stage=[[],[]]; component=[[],[]]; counts=[]
        for k in range(6):
            pair=[]
            for j in (k%2,1-k%2):
                m=(base,alt)[j]; start=time.perf_counter()
                bins,bounds,cost=m.pack_epoch_sharded_bins(offs,t,shards,16,sampler,hashes,one,128,k,layers)
                perm=m.build_serpentine_workmatched_perm(bounds,cost,16,2,64,5463,k)
                stage[j].append(time.perf_counter()-start)
                tick=time.perf_counter(); single=m.compute_bin_costs(bins,t,layers); component[j].append(time.perf_counter()-tick)
                assert single.tobytes()==cost.tobytes(); pair.append((bins,bounds,cost.tobytes(),perm.tobytes()))
            assert pair[0]==pair[1]; counts.append(len(bins))
        print('T',t,'one',one,'bin range',min(counts),max(counts),flush=True)
        for label,v in [('pack+perm',stage),('cost',component)]:
            print(label,'median ms',*[round(1000*statistics.median(x),3) for x in v],
                  'paired ratio',round(statistics.median(x/y for x,y in zip(*v)),3),'wins',sum(x>y for x,y in zip(*v)),flush=True)


if __name__=='__main__':main(Path(sys.argv[1]))
