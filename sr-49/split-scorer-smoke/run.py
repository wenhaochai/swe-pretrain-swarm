"""Scorer-mode split/fallback smoke, synthetic data only. Use --device cuda on an H100."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import tempfile

HERE=Path(__file__).resolve().parent
SOURCE='be06e96a6:sr-49/ink12-exact-split-stage/recipe/inkling_attn_fused.py'


def load(name,path):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);return m


def main():
    ap=argparse.ArgumentParser();ap.add_argument('--device',choices=['cpu','cuda'],required=True);args=ap.parse_args();cpu=args.device=='cpu'
    os.environ['TRITON_INTERPRET']='1' if cpu else '0'
    import torch
    torch.set_num_threads(1);device=torch.device('cpu' if cpu else 'cuda:0');torch.manual_seed(49)
    h,kv,d,dr,rel=(4,2,32,16,32) if cpu else (16,4,64,16,1024);dt=torch.float32 if cpu else torch.bfloat16
    key=(device.type,0,h,kv,d,dr,rel);lengths=[rel+1,3,rel+17];n=sum(lengths)
    src=subprocess.check_output(['git','show',SOURCE],text=True);old='        with torch.enable_grad():';assert src.count(old)==1
    with tempfile.TemporaryDirectory() as tmp:
        path=Path(tmp)/'inkling_attn_fused.py';path.write_text(src.replace(old,'        with torch.inference_mode(False), torch.enable_grad():'));m=load('inkling_attn_fused',path)
        if cpu:m.range=lambda *args:range(*(int(a.handle.data.item()) if hasattr(a,'handle') else a for a in args))
        with torch.inference_mode():
            ls=torch.tensor(lengths,device=device,dtype=torch.int32);end=ls.cumsum(0,dtype=torch.int32);ds=(end-ls).repeat_interleave(ls);de=end.repeat_interleave(ls)
            _,full,meta=m.precompute_attn_bounds(ds,de,n,rel,False,rel,max(lengths));assert meta[1][0].numel()==18 and full[1] is None
            shapes=[(n,h,d),(n,kv,d),(n,kv,d),(n,h,dr),(rel,dr),(n,h)];xs=[torch.randn(shape,device=device,dtype=dt)*.5 for shape in shapes]
            def forward(z):return m.inkling_attn_fused(*z,ds,de,False,rel,rel,bounds=full,split_meta=meta)
            if cpu:m._SPLIT_BAND_OK[key]=True  # exercise forward arithmetic, not CPU probe qualification
            else:assert not m._SPLIT_BAND_OK
            a=forward(xs);assert m._SPLIT_BAND_OK[key] and a.is_inference()
            changed=[v.clone() for v in xs];cut=lengths[0]//2
            for i in (0,1,2,3,5):changed[i][cut:lengths[0]]+=2
            b=forward(changed);assert torch.equal(a[:cut],b[:cut]) and torch.equal(a[lengths[0]:],b[lengths[0]:]) and not torch.equal(a[cut:lengths[0]],b[cut:lengths[0]])
            assert torch.equal(a,forward(xs));m._SPLIT_BAND_OK[key]=False;fallback=forward(xs)
            # Small host-side oracle, document by document; never copies a model or corpus.
            oracle=load('parity_oracle',HERE.parent/'split-band-ragged-parity/run.py');ref=oracle.dense([t.cpu() for t in xs],lengths,rel).float();a=a.float().cpu();fallback=fallback.float().cpu()
            tol=2e-5 if cpu else .02
            for out in (a,fallback):torch.testing.assert_close(out,ref,atol=tol,rtol=tol)
            print(json.dumps(dict(source=SOURCE,device=str(device),dtype=str(dt),probe='forced dispatch' if cpu else 'cold actual',lengths=lengths,far_rows=18,split_max_error=float((a-ref).abs().max()),fallback_max_error=float((fallback-ref).abs().max()),prefix_unchanged=True,other_documents_unchanged=True,replay_exact=True),indent=2))

if __name__=='__main__':main()
