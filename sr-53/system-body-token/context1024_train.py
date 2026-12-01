"""Controlled CPU diagnostic only. Share a tokenizer fit from the small train split between arms. Never submit this driver/checkpoint."""
import os,sys
from pathlib import Path
code,split,runroot,arm,seed=sys.argv[1:6]; steps=int(sys.argv[6]) if len(sys.argv)>6 else 64
assert steps>0 and steps%4==0
root=Path(runroot); sys.path.insert(0,code)
import train as tr
path=root/'paired_train_codec.json'; original=tr.fit_copy_tokenizer

def paired(*a,**kw):
    if path.exists(): return tr.M.CopyTikTok.load(str(path))
    t=original(*a,**kw);t.save(str(path));return t
tr.fit_copy_tokenizer=paired
sys.argv=['train','--data',split,'--out',str(root/(arm+seed)),'--seed',seed,'--max_steps',str(steps),'--batch','1','--seq_len','1024','--hidden','64','--layers','2','--mlp_dim','128','--heads','2','--kv_heads','2','--head_dim','32','--target_vocab','1024','--tok_fit_docs','12','--tok_fit_slice_toks','256','--tok_fit_max_mb','4','--compile','0','--ce_chunk','256','--log_every','16','--ptr_enable','0','--ema_enable','0','--prog_3stage','0']
assert arm in ('off','on')
if arm=='off': tr.M.CopyTikTok._split_system=lambda self,text:([],text)
sys.argv.extend(['--ctx_warmup','4','--orphan_prefix','128'])
# Capture consumed batches on the main thread, excluding the first unclocked warmup.
import numpy as np
counts=[]; orig_next=tr.StageLoader.next
def counted(loader,dev):
    batch=orig_next(loader,dev); cats=batch[6].detach().cpu().numpy(); valid=batch[7].detach().cpu().numpy().astype(bool)
    counts.append(np.bincount(cats[valid],minlength=10).tolist()); return batch
tr.StageLoader.next=counted
tr.main()
assert len(counts)==steps+1
arr=np.array(counts[1:]); args=arr[:,[6,7,9]].sum(1)
print('EXPOSURE',arm,seed,'categories',arr.sum(0).tolist(),'arg_targets',int(args.sum()),'arg_free_batches',int((args==0).sum()),'arg_by_step_quarter',args.reshape(4,-1).sum(1).tolist(),flush=True)
