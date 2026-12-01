"""Replay the recorded calibrator gain via the public logits interface (synthetic CPU)."""
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch

sys.path[:0] = [str(Path(sys.argv[1]).resolve()), '/task']
from calibrate import calibrate_dynamic_eval
import model as M
import pointer as P
from nanotb.score import assistant_spans, tool_call_spans, tool_args_spans, model_output_mask, span_bytes


def main():
    torch.manual_seed(24); torch.set_num_threads(1)
    names = ['<tool_call>', '</tool_call>', '<tool_response>', '</tool_response>', '<think>', '</think>', '<|eot_id|>', '<bos>', '<eos>']
    tokens = {x:256+i for i,x in enumerate(names)}
    tok = M.CopyTikTok(r'(?s:.)', {bytes([i]):i for i in range(256)}, tokens, 265, 263, 264)
    T=96; device=torch.device('cpu'); c=dict(M.CONFIG, layers=20, mlp_dim=64, hidden=32, heads=4, kv_heads=4, vocab=265, bos_id=263, eos_id=264, eot_id=262, seq_len=T)
    net=M.MHGAU(c).eval(); ptr=P.SessionPointer(32,*P.tables(tok,M.build_transducer_conjugate_tables(tok,265)[2])).eval()
    docs=[]
    for word in ('map','owl','oak','bay','tin','log','red','elm','ash','sun'):
        cmd=' '.join([word]*15); args={'command':cmd}
        docs.append('<tool_response>'+cmd+'</tool_response><|start_header_id|>assistant<|end_header_id|>\n<tool_call>\n'+json.dumps({'name':'shell','arguments':args})+'\n</tool_call><|eot_id|>')
    cfg,info=calibrate_dynamic_eval(net,tok,None,docs,T,128,device,0,1,False,pointer=ptr)
    assert 'bonus' in cfg and info['val_docs']==2 and info['val_positions']>0
    reports=[]
    for dyn in ({},json.loads(json.dumps(cfg))):
        wrap=M._M(net,tok,device,T,dyn_cfg=dyn);wrap.pointer=ptr; loss=0.; count=0
        for text in docs[::5]:
            ids=tok.encode(text); spans=tool_args_spans(text,tool_call_spans(text,assistant_spans(text)))
            active=np.flatnonzero(model_output_mask(text,np.array(tok.token_offsets(text)),spans));count+=span_bytes(text,spans)
            seen=set()
            for lo in range(0,len(ids),T//2):
                win=ids[lo:lo+T]; end=lo+len(win); rows=[int(i) for i in active if lo<i<end and int(i) not in seen]; seen.update(rows)
                if rows:
                    logits=wrap.logits(torch.tensor([win]))[0]; ix=torch.tensor(rows)-lo
                    loss+=torch.nn.functional.cross_entropy(logits[ix-1],torch.tensor(win)[ix],reduction='sum').item()
                if end==len(ids): break
            assert seen==set(active)
        reports.append(loss/(count*math.log(2)))
    delta=reports[0]-reports[1]; error=abs(delta-info['val_gain_bpb']);print('held-out replay: baseline, with_bonus, delta, delta_error',*reports,delta,error)
    assert abs(reports[0]-info['val_pointer_baseline_bpb'])<1e-5 and error<1e-5

if __name__=='__main__': main()
