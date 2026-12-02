"""CPU-only paired timing of sorted global embedding row discovery, excluding loader I/O."""
import json
from pathlib import Path
import sys
from time import perf_counter_ns
from unittest.mock import patch
import numpy as np

sys.path[:0]=[str(Path(__file__).resolve().parent/'recipe'),'/task']
import train as T


def main(out):
    src=T.load_tokens('/data/train'); batch=16; n=32768; vocab=T.M.CONFIG['vocab']
    with patch.object(T.threading.Thread,'start',lambda self:None):
        loader=T.Loader(src,n,batch,0,8,42)
    def hist(x): return np.flatnonzero(np.bincount(x,minlength=vocab))
    methods=[np.unique,hist]; times=[]; sizes=[]
    for step in range(33):
        x=np.concatenate([loader.window(step*batch+i) for i in range(batch)])
        assert x.min()>=0 and x.max()<vocab
        results=[None,None]; ms=[None,None]
        for j in ((0,1) if step%2==0 else (1,0)):
            t=perf_counter_ns(); results[j]=methods[j](x); ms[j]=(perf_counter_ns()-t)*1e-6
        assert results[0].dtype==results[1].dtype==np.int64 and np.array_equal(*results)
        if step: times.append(ms); sizes.append(len(results[0]))
    v=np.array(times); result=dict(numpy=np.__version__,batches=len(v),tokens_per_batch=n*batch,rows_range=[min(sizes),max(sizes)],
        median_ms_unique_hist=np.median(v,0).tolist(),median_paired_hist_over_unique=float(np.median(v[:,1]/v[:,0])),hist_faster_batches=int((v[:,1]<v[:,0]).sum()),all_ids_equal=True)
    with out.open('x') as f: json.dump(result,f,indent=2); f.write('\n')
    print(result)


if __name__=='__main__': main(Path(sys.argv[1]))
