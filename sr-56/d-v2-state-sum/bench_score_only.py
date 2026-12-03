"""H100 scorer-operator ABBA, with separate dispatch/parity admission. Replay emits no timings."""
from contextlib import ExitStack
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import sys
import tempfile
from unittest.mock import patch

here=Path(__file__).resolve().parent;sys.path[:0]=[str(here),'/opt/start/data_ref']


def run(native,tmp,weights=False):
    import torch
    import inkling_attnres_v2 as stock
    from bench_direct import measure
    from score_only import build
    if native and not (torch.cuda.is_available() and 'H100' in torch.cuda.get_device_name() and torch.cuda.get_device_capability()==(9,0)):raise RuntimeError('requires native H100; no timing')
    device='cuda' if native else 'cpu';d=1024 if native else 65;mods={'stock':stock,'output_only':build(tmp)};rows=[];g=torch.Generator(device=device).manual_seed(5686)
    control,treatment='stock','output_only'
    if weights:
        from score_weights import unpacked
        control,treatment='output_only','separate_weights';mods[treatment]=unpacked(tmp)
    def rand(shape,dt):return torch.randn(shape,device=device,generator=g).to(dt)
    with ExitStack() as env:
        if not native:
            torch.set_num_threads(1);sys.path.append(str(Path(sys.argv[2]).resolve()));from check_parity import enable_interpreter_rne
            enable_interpreter_rne(env)
            for m in mods.values():env.enter_context(patch.object(m,'_use_triton',return_value=True))
        for n in ((511,512,513,32768) if native else (7,11)):
            for nb in (1,3):
                bf=torch.bfloat16;fp=torch.float32;p=rand((n,d),bf);args=([rand((n,d),bf) for _ in range(nb)],p,rand((3,1,d),fp),*[rand((d,),fp) for _ in range(3)],1e-6,bf)
                for inf in (False,True):
                    with (torch.inference_mode() if inf else torch.no_grad()):
                        fns={tag:(lambda m=m:m.block_attn_res_rms_norm_3way(*args)) for tag,m in mods.items()};out={}
                        for tag,m in mods.items():
                            name='_ar_nq_fwd_kernel' if tag=='stock' else '_score_only_kernel';fn=getattr(m,name);hits=[]
                            class Trace:
                                def __getitem__(self,grid):hits.append(grid);return fn[grid]
                            with patch.object(m,name,Trace()),patch.object(torch,'stack',wraps=torch.stack) as pack:out[tag]=fns[tag]()
                            assert pack.call_count==int(tag!='separate_weights')
                            rr=m._rows_per_cta(n,m._pick_block_d(d),nb,3);assert hits==[((n+rr-1)//rr,3)]
                        for other in set(out)-{'stock'}:
                            for a,b in zip(out['stock'],out[other],strict=True):assert a.dtype==b.dtype==bf and a.shape==b.shape==(n,d) and torch.isfinite(a).all() and torch.equal(a.view(torch.int16),b.view(torch.int16))
                        del out,a,b
                        r=dict(n=n,d=d,depth=nb,inference=inf,exact=3*n*d);rows.append(r)
                        if native:
                            blocks=[dict(arm=tag,**measure(fns[tag])) for tag in (control,treatment,treatment,control)];assert all(math.isfinite(t) and t>0 for b in blocks for t in b['ms']);med=[statistics.median(b['ms']) for b in blocks];r.update(blocks=blocks);r[control+'_over_'+treatment]=[med[0]/med[1],med[3]/med[2]]
    return dict(kind='native-score-operator' if native else 'replay-no-timing',device=torch.cuda.get_device_name() if native else 'cpu',sources={tag:hashlib.sha256(Path(m.__file__).read_bytes()).hexdigest() for tag,m in mods.items()},rows=rows)


if __name__=='__main__':
    if not __debug__ or sys.argv[1] not in ('replay','native'):raise ValueError('expected native or replay SHIM')
    weights=sys.argv[-1]=='--weights';assert len(sys.argv)==(2 if sys.argv[1]=='native' else 3)+int(weights)
    native=sys.argv[1]=='native';os.environ['TRITON_INTERPRET']=str(int(not native))
    with tempfile.TemporaryDirectory() as t:print(json.dumps(run(native,Path(t),weights)))
