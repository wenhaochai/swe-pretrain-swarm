"""Frozen crossover: supply the identity scorer recipe and a prespecified evaluation scale."""
import argparse, hashlib, json, sys
from pathlib import Path
import numpy as np
import torch
from tokenizers import Tokenizer

p=argparse.ArgumentParser(description=__doc__)
p.add_argument('recipe',type=Path); p.add_argument('seed',type=int); p.add_argument('out',type=Path)
p.add_argument('checkpoint',type=Path); p.add_argument('eval_scale',type=float); a=p.parse_args(); sys.path[:0]=[str(a.recipe.resolve()),str(Path(__file__).resolve().parent),'/task']
import model as M
import train as T
from native_panel import panel
from nanotb import bpb, score
from nanotb.appl import decode_offsets


def main():
    torch.set_num_threads(1); torch.manual_seed(a.seed); root=a.out.resolve(); root.mkdir()
    n=128; cfg=dict(M.CONFIG,seq_len=n,hidden=32,inter=64,layers=2,heads=4,kv_heads=4,head_dim=8)
    net=M.Qwen3(cfg); net.load_state_dict(torch.load(a.checkpoint/'model.pt',map_location='cpu',weights_only=True)); net.eval(); head=net.lm_head.weight
    co,si=M.rope_tables(n,8,cfg['rope_theta'],'cpu'); tok=Tokenizer.from_file('/data/tokenizer/tokenizer.json'); m=M._M(net,tok,torch.device('cpu'),n); rows=[]; checked=False
    with torch.no_grad():
        w=head.bfloat16().T
        for text,spans,nb in panel(score):
            ids=m.tokenize(text); assert m.detokenize(ids)==text; off=decode_offsets(m,ids,text); pos=np.flatnonzero(score.model_output_mask(text,off,spans)); bits=0.; seen=0
            for lo,hi,start,pre in bpb.plan(len(ids),n,None,ids[0]):
                assert not pre; at=pos[(pos>=max(start,lo+1))&(pos<hi)]
                if not len(at): continue
                x=torch.tensor(ids[lo:hi]); j=torch.tensor(at-lo-1); cu,mx=M.doc_boundaries(x[None]); h=net.hidden(x,co[:len(x)],si[:len(x)],cu,mx); logits=a.eval_scale*(h[j]@w).float()
                if not checked:
                    torch.testing.assert_close(logits,a.eval_scale*m.logits(x[None])[0,j],rtol=0,atol=0); checked=True
                bits+=float(bpb._bits_of(logits,x[j+1]).sum()); seen+=len(at)
            assert seen==len(pos) and seen>0; rows.append([nb,seen,bits])
    assert checked and len(rows)==24 and sum(r[0] for r in rows)==151097
    (root/'rows.json').write_text(json.dumps(rows)); print('held TRAIN BPB',sum(r[2] for r in rows)/sum(r[0] for r in rows),flush=True)


if __name__=='__main__': main()
