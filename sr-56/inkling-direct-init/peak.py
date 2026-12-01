"""Fresh Linux process CPU high-water RSS across stock construction + initialization."""
import argparse, json, resource, sys
from pathlib import Path
from time import perf_counter
import torch

p=argparse.ArgumentParser(); p.add_argument('source'); p.add_argument('--seed',type=int,default=56); p.add_argument('--candidate',action='store_true'); a=p.parse_args()
sys.path.insert(0,str(Path(a.source).resolve())); import model as M
sys.path.insert(0,str(Path(__file__).resolve().parent)); from direct_init import init_weights
torch.set_num_threads(1); torch.manual_seed(a.seed)
rss=lambda:resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
before=rss(); t=perf_counter(); model=M.Inkling2Mini(M.CONFIG); ctor=perf_counter()-t; after_ctor=rss(); t=perf_counter()
(init_weights if a.candidate else M.Inkling2Mini.init_weights)(model,a.seed)
print(json.dumps(dict(seed=a.seed,candidate=a.candidate,before_KiB=before,after_ctor_KiB=after_ctor,after_init_KiB=rss(),ctor_seconds=ctor,init_seconds=perf_counter()-t)))
