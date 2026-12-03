"""Run the staged first-call probe with two differentiable CPU stand-ins (not attention tests)."""
import contextlib
import difflib
import importlib.util
import io
import json
import os
from pathlib import Path
import subprocess
import tempfile
from unittest.mock import patch

import torch

HERE=Path(__file__).resolve().parent
SOURCE='be06e96a6:sr-49/ink12-exact-split-stage/recipe/inkling_attn_fused.py'


def check(mod,mode,bad):
    mod._SPLIT_BAND_OK.clear(); calls=[]
    def fake(q,k,v,r,p,s,*unused):
        calls.append(torch.is_inference_mode_enabled())
        return q+k+v+r+p.mean()+s.unsqueeze(-1)
    def split(*args):return fake(*args)*(1.5 if bad else 1.)
    ctx={'grad':torch.enable_grad,'no_grad':torch.no_grad,'inference':torch.inference_mode}[mode]
    with patch.object(mod.InklingAttnFused,'apply',fake),patch.object(mod.SplitBandInklingAttn,'apply',split),ctx():
        before=(torch.is_grad_enabled(),torch.is_inference_mode_enabled());capture=io.StringIO()
        with contextlib.redirect_stdout(capture):
            cold=mod._probe_split_band_cuda(torch.device('cpu'),1,1,4,4,32);n=len(calls)
            warm=mod._probe_split_band_cuda(torch.device('cpu'),1,1,4,4,32)
        assert cold==warm and len(calls)==n and before==(torch.is_grad_enabled(),torch.is_inference_mode_enabled())
    return dict(enabled=cold,op_inference_flags=calls,log=capture.getvalue().strip())


def main():
    torch.set_num_threads(1);src=subprocess.check_output(['git','show',SOURCE],text=True);old='        with torch.enable_grad():';assert src.count(old)==1
    fixed=src.replace(old,'        with torch.inference_mode(False), torch.enable_grad():');diff=''.join(difflib.unified_diff(src.splitlines(True),fixed.splitlines(True),'a/inkling_attn_fused.py','b/inkling_attn_fused.py'))
    rows={}
    with tempfile.TemporaryDirectory() as tmp,patch.dict(os.environ,{'RANK':'0','NANOTB_DISABLE_SPLIT_BAND':'0'}):
        for key,text in [('original',src),('candidate',fixed)]:
            f=Path(tmp)/(key+'.py');f.write_text(text);spec=importlib.util.spec_from_file_location(key,f);m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
            rows[key]={}
            for mode in ('grad','no_grad','inference'):
                for bad in (False,True):
                    r=check(m,mode,bad);expected=not bad and not (key=='original' and mode=='inference');assert r['enabled']==expected,r
                    if key=='original' and mode=='inference':assert 'probe exception:' in r['log'] and r['op_inference_flags']==[True]
                    else:assert 'probe exception:' not in r['log'] and r['op_inference_flags']==[False,False]
                    rows[key][mode+('_mismatch' if bad else '_match')]=r
    (HERE/'probe.patch').write_text(diff);(HERE/'results.json').write_text(json.dumps(dict(source=SOURCE,torch=str(torch.__version__),cases=rows),indent=2)+'\n')
    print(rows['original']['inference_match']);print(rows['candidate']['inference_match']);print(rows['candidate']['inference_mismatch'])

if __name__=='__main__':main()
