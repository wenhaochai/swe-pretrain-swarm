"""Eager allocator events for directions alone. Not RSS or trainer peak memory."""
import json
import sys
from pathlib import Path
import torch
sys.path[:0]=[str(Path(sys.argv[1]).resolve()),str(Path(__file__).resolve().parent)]
from nesterov import directions
import model
with torch.device('meta'):
    m=model.Inkling2Mini(model.CONFIG)
shapes=[p.shape for b in m.layers for p in b.parameters() if p.ndim==2]
torch.set_num_threads(1)
g=[torch.ones(s) for s in shapes];buf=[torch.ones_like(p) for p in g]
rows=[]
for f in (lambda:torch._foreach_add(g,torch._foreach_mul(buf,.95)),lambda:directions(g,buf,.95)):
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],profile_memory=True) as prof:
        out=f()
    ev={e.key:e.self_cpu_memory_usage for e in prof.key_averages() if e.self_cpu_memory_usage}
    rows.append(dict(operator_bytes=ev,positive_self_bytes=sum(max(v,0) for v in ev.values())))
    del out
print(json.dumps(dict(matrices=len(g),list_bytes=sum(p.numel()*p.element_size() for p in g),arms=rows)))
