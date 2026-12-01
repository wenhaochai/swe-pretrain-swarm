"""Controlled CPU diagnostic only. Share a tokenizer fit from the small train split between arms. Never submit this driver/checkpoint."""
import os,sys
from pathlib import Path
code,split,runroot,arm,seed=sys.argv[1:]; root=Path(runroot); sys.path.insert(0,code)
import train as tr
path=root/'paired_train_codec.json'; original=tr.fit_copy_tokenizer

def paired(*a,**kw):
    if path.exists(): return tr.M.CopyTikTok.load(str(path))
    t=original(*a,**kw);t.save(str(path));return t
tr.fit_copy_tokenizer=paired
sys.argv=['train','--data',split,'--out',str(root/(arm+seed)),'--seed',seed,'--max_steps','64','--batch','2','--seq_len','512','--hidden','64','--layers','2','--mlp_dim','128','--heads','2','--kv_heads','2','--head_dim','32','--target_vocab','1024','--tok_fit_docs','12','--tok_fit_slice_toks','256','--tok_fit_max_mb','4','--compile','0','--ce_chunk','256','--log_every','16','--ptr_enable','0','--ema_enable','0','--prog_3stage','0']
if arm in ('fraction_on','fraction_off'):
    sys.argv.extend(['--ctx_warmup','2','--orphan_prefix','64'])
if arm in ('blanket','fraction_off'): sys.argv.extend(['--orphan_damp','0'])
tr.main()
