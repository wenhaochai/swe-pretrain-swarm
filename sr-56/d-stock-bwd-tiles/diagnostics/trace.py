import os,sys
from pathlib import Path
from contextlib import ExitStack
from unittest.mock import patch
root=Path(__file__).resolve().parents[2]/'d-prod-ar-replay'
os.environ.update(CUDA_VISIBLE_DEVICES='',TRITON_INTERPRET='1')
sys.path.insert(0,str(root/'diagnostics')); import fit_args as f
from fit_args import M,ar,port,torch
import triton
from collections import Counter

torch.set_num_threads(1)
items=f.windows('/data/train/sessions.jsonl.gz',40,9); item=items[0]
c=dict(M.CONFIG,loop_num_passes=1,hidden=32,inter=48,heads=2,kv_heads=1,head_dim=16,d_rel=4,rel_extent=16,sliding_window_size=16,vocab=256)
def run(arm,intervene=None):
    torch.manual_seed(5657); net=M.Inkling2Mini(c); net.init_weights(5657); net.train(); data={}; i=None
    def record(k,x):
        if isinstance(x,torch.Tensor): data[i,k]=x.detach().clone()
    def profiler(fr,event,res):
        nonlocal i
        file=fr.f_code.co_filename; name=fr.f_code.co_name
        if file not in (M.__file__,port.__file__): return
        if name not in ('pre','_block_pre','post','_block_post','_block_attn','mlp_tail','_mlp_and_sconv','_full_attn_pre','_sliding_attn_pre','hidden'): return
        d=fr.f_locals
        if name in ('pre','_block_pre'):
            if event=='call':
                i=(d.get('blk') or d['b']).layer_idx; record('h',d.get('hidden_states',d.get('h')))
                for j,x in enumerate(d.get('blocks',d.get('normed_blocks'))): record('history'+str(j),x)
            elif event=='return':
                for k,x in zip(['x','q','k','v','rel','sinks'],res): record(k,x)
        elif event=='call' and name in ('_full_attn_pre','_sliding_attn_pre'):
            for k in ('q_in','k_in','v_in'): record(k,d[k])
        elif event=='return':
            if name=='_block_attn': record('attn',res)
            elif name in ('post','_block_post'):
                record('nbr',res[1]); record('residual',d['residual']); record('post',res[0]); record('stockmix',d.get('m_in'))
            elif name in ('mlp_tail','_mlp_and_sconv'): record('mlpin',d['h']); record('mlpout',res)
            elif name=='hidden': record('final',res)
    with ExitStack() as s:
        f.enable_interpreter_rne(s); s.enter_context(patch.object(M,'_BLOCK_AR',M._fused_block_attn_res));
        if arm!='stock':
            s.enter_context(patch.object(port,'_eligible',lambda net,ids,n: net.training and torch.is_grad_enabled() and n==1)); s.enter_context(patch.object(ar,'_use_triton',lambda *a: True));
            if intervene: intervene(s,net,lambda:i,data)
            s.callback(port.install(M,compile_mlps=False))
        sys.setprofile(profiler)
        try: l=f.loss(net,item)/(len(item[0])-item[1])
        finally: sys.setprofile(None)
    return data,l.item()

def delta(a,b):
    return ((a!=b).sum().item(),(a.float()-b.float()).abs().max().item())

def summarize(ref,test):
    keys=['h','q_in','k_in','v_in','q','k','v','rel','sinks','attn','nbr','residual','mlpin','mlpout','post','final']
    for i in range(12): print(i, {k:delta(ref[i,k],test[i,k]) for k in keys if (i,k) in ref and (i,k) in test and not torch.equal(ref[i,k],test[i,k])},flush=True)
if __name__=='__main__':
    print(torch.__version__,triton.__version__,len(item[0]),item[1]); ref,ls=run('stock'); test,lt=run('tiled'); print(ls,lt); summarize(ref,test)
