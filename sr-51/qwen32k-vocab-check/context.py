"""CPU context transfer check: python -IB context.py PRIOR PANEL NEW_RESULT."""
import json
from pathlib import Path
import sys

import numpy as np
import torch


@torch.inference_mode()
def main():
    prior,panel,dest=map(lambda x:Path(x).resolve(),sys.argv[1:]); assert not dest.exists(); torch.set_num_threads(4)
    sys.path[:0]=[str(prior/'directed'),'/task']; from model import Net
    from codec import CopyTikTok
    from data import SourceDecoder
    from nanotb import bpb,score
    from nanotb.appl import decode_offsets
    src=np.memmap('/data/train/tokens.bin',mode='r',dtype='uint32'); offs=np.load('/data/train/offsets.npy',allow_pickle=False); dec=SourceDecoder('/data/tokenizer/tokenizer.json'); texts=[]
    for idx in np.load(panel/'eval_ids.npy',allow_pickle=False):
        lo,hi=offs[idx]; hi-=int(src[hi-1]==dec.eos_id);texts.append(b''.join(map(dec.pb.__getitem__,src[lo:hi].tolist())).decode())
    base=prior/'results'; orig=json.loads((base/'results.json').read_text()); res=[]
    for seed in (0,1):
        dirs=[base/f'{seed}-{i}' for i in (0,1)]; assert (dirs[0]/'tokenizer.json').read_bytes()==(dirs[1]/'tokenizer.json').read_bytes(); tok=CopyTikTok.load(str(dirs[0]/'tokenizer.json'))
        from types import SimpleNamespace
        codec=SimpleNamespace(detokenize=tok.decode,tokenize=tok.encode)
        nets=[]
        for d in dirs:
            cfg=json.loads((d/'config.json').read_text()); assert cfg['context']==128;cfg['context']=1024;net=Net(cfg).eval();net.load_state_dict(torch.load(d/'model.pt',map_location='cpu',weights_only=True));nets.append(net)
        rng=np.random.default_rng(527);per=[]
        for text in texts:
            ids=tok.encode(text); assert tok.decode(ids)==text; spans=score.tool_args_spans(text,score.tool_call_spans(text,score.assistant_spans(text))); nb=score.span_bytes(text,spans)
            pos=np.flatnonzero(score.model_output_mask(text,decode_offsets(codec,ids,text),spans)); sel=np.sort(rng.choice(pos,min(len(pos),32),replace=False)); sums=np.zeros(4)
            for t,ctx in enumerate([128,1024]):
                seen=0
                for lo,hi,s,pre in bpb.plan(len(ids),ctx-1,tok.bos_id,ids[0]):
                    at=sel[(sel>=max(s,lo+1-int(pre)))&(sel<hi)]
                    if not len(at): continue
                    # Prefix-only evaluation omits the causal suffix; project just scored rows.
                    x=torch.tensor(([tok.bos_id] if pre else [])+ids[lo:at[-1]])[None]; j=torch.tensor(at-lo+int(pre)-1); target=torch.tensor([ids[i] for i in at]);seen+=len(at)
                    for k,net in enumerate(nets): sums[2*t+k]+=bpb._bits_of(net.head(net.hidden(x)[0,j]),target).sum()
                assert seen==len(sel) and seen>0
            per.append([nb,*(sums*len(pos)/len(sel))])
        p=np.array(per); tot=p.sum(0); vals=tot[1:]/tot[0]; assert np.allclose(vals[:2],orig[seed]['bpb'],atol=1e-5,rtol=0),(vals,orig[seed]); boot=p[np.random.default_rng(52).integers(len(p),size=(10000,len(p)))].sum(1); b=boot[:,1:]/boot[:,0,None]
        contrasts={}
        for name,weights in [('directed_at_1024',[0,0,-1,1]),('ordinary_context',[-1,0,1,0]),('directed_context',[0,-1,0,1]),('interaction',[1,-1,-1,1])]:
            contrasts[name]=dict(delta=float(vals@weights),interval=np.quantile(b@weights,[.025,.975]).tolist(),wins=int((p[:,1:]@weights<0).sum()))
        res.append(dict(seed=seed,order=['ordinary_128','directed_128','ordinary_1024','directed_1024'],bpb=vals.tolist(),contrasts=contrasts)); print(res[-1],flush=True)
    with dest.open('x') as f: json.dump(res,f,indent=2);f.write('\n')


if __name__=='__main__': main()
