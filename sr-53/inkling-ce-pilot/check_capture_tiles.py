"""Count static Dynamo graphs without Inductor/CUDA; validate CE side effects on views."""
import json,sys
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from paired_ce import reference,ce_chunk

torch.set_num_threads(1);torch.manual_seed(5328)
n,v,d=2047,2048,32
W=torch.randn(v,d).bfloat16();W0=W.clone();counts=[[],[]];fns=[]
for k,fn in enumerate((reference,ce_chunk)):
    def backend(gm,example_inputs,k=k):
        counts[k].append(len(list(gm.graph.nodes)));return gm.forward
    fns.append(torch.compile(fn,backend=backend,fullgraph=True,dynamic=False))
passes=[]
for rep in range(3):
    h=torch.randn(n,d).bfloat16();y=torch.randint(v,(n,));y[::3]=v-1;w=torch.ones(n);inv=1/w.sum().clamp(min=1)
    inputs=[a.clone() for a in (h,y,w,inv)];outputs=[torch.full((n+2,v),99,dtype=torch.bfloat16) for _ in fns];graph_counts=[]
    for i in range(0,n,256):
        sl=slice(i,i+256);args=h[sl],W,y[sl],w[sl],inv;m=len(y[sl]);expected=torch.empty(m,v,dtype=torch.bfloat16);loss=reference(*args,expected)
        for k,fn in enumerate(fns):
            out=outputs[k];lo=i+int(rep==2);hi=lo+m;dst=out[lo:hi];before=out[:lo].clone();after=out[hi:].clone()
            l=fn(*args,dst);assert torch.equal(l,loss) and torch.equal(dst,expected)
            assert torch.equal(before,out[:lo]) and torch.equal(after,out[hi:])
        graph_counts.append([len(x) for x in counts])
    assert all(torch.equal(a,b) for a,b in zip(inputs,(h,y,w,inv))) and torch.equal(W,W0)
    passes.append(graph_counts)
print(json.dumps(dict(torch_version=torch.__version__,nodes_per_graph=counts,cumulative_graphs_after_each_tile=passes,checked_entries_per_arm=n*v*3)))
