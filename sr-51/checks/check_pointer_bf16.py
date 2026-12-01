"""Exercise production BF16 fit and scorer paths with a local train smoke checkpoint.
Run on CPU from /, python -B -I script.py TRUSTED_SOURCE TRAIN_SMOKE_CHECKPOINT.
No checkpoint, learned value or corpus-derived file is part of the submission.
"""
import os
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

assert sys.flags.isolated and not sys.flags.optimize and os.environ['CUDA_VISIBLE_DEVICES']==''
os.environ['NANOTB_CPU_BF16_TEST']='1'
sys.path.insert(0,str(Path(sys.argv[1]).resolve()))
import numpy as np
import torch
import model as M
import fit_pointer as FP
from pointer import call_positions

torch.set_num_threads(1); torch.manual_seed(51)
r=M.load(sys.argv[2],torch.device('cpu')); tok=r.tok; assert r.pointer is not None
q0,q1=map(tok.token_to_id,('<tool_call>','</tool_call>'))
gen=np.random.default_rng(51); ids=gen.integers(0,256,size=(8,208),dtype=np.int64); ids[:,1]=q0; ids[:,174]=q1; ids[:,-1]=r.eos_id
cats=np.zeros_like(ids,dtype=np.uint8); cats[:,2:174]=6
starts=np.arange(len(ids))*ids.shape[1]; offs=np.stack([starts,starts+ids.shape[1]],1)
orig_hidden=r.model.hidden; dtypes=[]
def record(*args,**kwargs):
    h=orig_hidden(*args,**kwargs)
    if isinstance(h,tuple): dtypes.extend(t.dtype for t in h)
    return h
r.model.hidden=record
with tempfile.TemporaryDirectory() as out:
    head,info=FP.fit(r.model,tok,ids.ravel(),cats.ravel(),offs,SimpleNamespace(canon_lut=r.pointer.canon.cpu().numpy()),0,1,51,[0,1,2,3],[4,5,6,7],out,n_steps=2,force_save=True)
    assert np.isfinite(info['pointer_bpb']) and info['val_bytes']>0
    assert all(p.grad is not None and p.grad.isfinite().all() and p.dtype==torch.float32 for p in head.parameters())
    r.pointer=head.eval()
    inputs=torch.tensor(ids[:2]); cut=142
    assert call_positions(inputs[0],q0,q1,r.eot_id).numel()>128
    for calibrated in ([False,True] if hasattr(head,'configure_copy_shift') else [False]):
        if calibrated: head.configure_copy_shift({'global':0.25,'residual':0.5})  # synthetic test only
        pair=r.logits(inputs); prefix=r.logits(inputs[:1,:cut]); again=r.logits(inputs[:1]); assert torch.isfinite(pair).all()
        diff=float((pair[0,:cut]-prefix[0]).abs().max()); state=float((pair[0]-again[0]).abs().max()); assert max(diff,state)<1e-4,(diff,state)
        active=call_positions(inputs[0],q0,q1,r.eot_id); norm=float(pair[0,active].logsumexp(1).abs().max()); assert norm<1e-5,norm
        print('calibrated',calibrated,'active',len(active),'prefix/batch/errors',diff,state,'norm',norm)
assert dtypes and set(dtypes)=={torch.bfloat16},set(dtypes)
print('PASS: production trunk returned',len(dtypes),'BF16 states, pointer gradients finite, val bytes',info['val_bytes'])
