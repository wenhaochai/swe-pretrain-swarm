"""python -I -B scorer_check.py /opt/start/arch/inkling_2_mini/model.py"""
import importlib.util,json,statistics,sys,time
from pathlib import Path
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from score_mix import message_attn_res_all as tiled
s=importlib.util.spec_from_file_location('ref',sys.argv[1]);M=importlib.util.module_from_spec(s);s.loader.exec_module(M)
torch.set_num_threads(1);torch.manual_seed(55)
ref=M.message_attn_res_all;M.EOS_ID=511
c=dict(M.CONFIG,vocab=512,hidden=64,inter=96,heads=2,kv_heads=1,head_dim=32,d_rel=8,rel_extent=32,sliding_window_size=64)
with torch.inference_mode():
    net=M.Inkling2Mini(c);net.init_weights(55);net.eval();net.message_queries.normal_()
    scorer=M._M(net,None,torch.device('cpu'),c['seq_len'])
    x=torch.randint(0,511,(1,513));x[:,247]=511
    suffix=x.clone();suffix[:,257:]=(suffix[:,257:]+37)%511
    predoc=x.clone();predoc[:,:247]=(predoc[:,:247]+19)%511
    def call(fn,x):
        M.message_attn_res_all=fn
        return scorer.logits(x)
    gold=call(ref,x);assert torch.isfinite(gold).all()
    # Negative control: establish that damaging cross-pass messages actually affects this scorer.
    dropped=call(lambda *args:torch.zeros_like(ref(*args)),x)
    diff=(gold-dropped).abs().max().item();assert diff>0
    for fn in (ref,tiled):
        assert torch.equal(call(fn,x),gold)
        ys=call(fn,suffix);yp=call(fn,predoc)
        assert torch.equal(ys[:,:257],gold[:,:257]) and not torch.equal(ys[:,257:],gold[:,257:])
        assert torch.equal(yp[:,248:],gold[:,248:]) and not torch.equal(yp[:,:247],gold[:,:247])
        assert torch.equal(call(fn,x),gold)
    times={'reference':[],'tiled':[]}
    for _ in range(3):
        for arm,fn in [('reference',ref),('tiled',tiled),('tiled',tiled),('reference',ref)]:
            t=time.perf_counter();y=call(fn,x);times[arm].append(time.perf_counter()-t);assert torch.equal(y,gold)
    print(json.dumps(dict(shape=list(gold.shape),prefix=257,second_doc_start=248,max_zero_message_delta=diff,seconds=times,median_ms={k:1000*statistics.median(v) for k,v in times.items()})))
