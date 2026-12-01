"""TRAIN-only matched-target context extension probe; no optimizer or scoring-time updates."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for k in ('recipe','checkpoints','panel','output'):
        p.add_argument(k,type=Path)
    p.add_argument('--interpolate',action='store_true')
    a = p.parse_args(); sys.path[:0] = [str(a.recipe), '/task']
    from codec import CopyTikTok
    from data import SourceDecoder
    from model import Net, load
    from nanotb import score
    from nanotb.appl import decode_offsets
    torch.set_num_threads(1)
    src=np.memmap('/data/train/tokens.bin',mode='r',dtype='uint32'); offsets=np.load('/data/train/offsets.npy')
    decoder=SourceDecoder('/data/tokenizer/tokenizer.json'); out=[]
    for seed in (0,1):
        ck=a.checkpoints/f'{seed}-1'; c=json.loads((ck/'config.json').read_text()); assert c['context']==128
        tok=CopyTikTok.load(str(ck/'tokenizer.json')); ref=load(ck,'cpu')
        # Only the nonpersistent deterministic RoPE tables need extending.
        net=Net(dict(c,context=1024)).eval(); net.load_state_dict(ref.net.state_dict(),strict=True)
        if a.interpolate:
            from copy import deepcopy
            scaled=deepcopy(net); hd=c['dim']//c['heads']
            phase=torch.outer(torch.arange(1024)/8,500000**(-torch.arange(0,hd,2)/hd)).repeat(1,2)[:,None,:]
            scaled.cos.copy_(phase.cos()); scaled.sin.copy_(phase.sin())
            torch.testing.assert_close(scaled.cos[::8],net.cos[:128],rtol=0,atol=0)
            torch.testing.assert_close(scaled.sin[::8],net.sin[:128],rtol=0,atol=0)
            arms=((1024,net),(1024,scaled))
        else: arms=((128,net),(1024,net))
        rows=[]
        for i in np.load(a.panel/'eval_ids.npy'):
            lo,hi=offsets[i]; hi-=int(src[hi-1]==decoder.eos_id)
            text=b''.join(map(decoder.pb.__getitem__,src[lo:hi].tolist())).decode(); ids=tok.encode(text)
            assert tok.decode(ids)==text
            spans=score.tool_args_spans(text,score.tool_call_spans(text,score.assistant_spans(text)))
            mask=score.model_output_mask(text,decode_offsets(ref,ids,text),spans)
            at=np.flatnonzero(mask); at=at[at>=1024]; rng=np.random.default_rng([50,int(i),seed]); at=rng.choice(at,min(48,len(at)),replace=False)
            if not len(at): continue
            ids=torch.tensor(ids); sums=np.zeros(2)
            for j in range(0,len(at),4):
                ix=torch.tensor(at[j:j+4]); target=ids[ix]
                for k,(n,arm) in enumerate(arms):
                    x=ids[ix[:,None]+torch.arange(-n,0)]; z=arm.head(arm.hidden(x)[:,-1])
                    if not a.interpolate and k==0 and j==0 and not rows:
                        torch.testing.assert_close(z,ref.logits(x)[:,-1],rtol=1e-5,atol=1e-5)
                    sums[k]+=float(F.cross_entropy(z.double(),target,reduction='sum'))/np.log(2.)
            rows.append([len(at),*sums])
        v=np.array(rows); total=v.sum(0); b=total[1:]/total[0]; bt=v[np.random.default_rng(52).integers(len(v),size=(2000,len(v)))].sum(1)
        out.append(dict(seed=seed,targets=int(total[0]),repos=len(v),bits_per_sampled_target=b.tolist(),long_minus_short=float(b[1]-b[0]),long_wins=int((v[:,2]<v[:,1]).sum()),interval=np.quantile((bt[:,2]-bt[:,1])/bt[:,0],[.025,.975]).tolist()))
        if a.interpolate:
            baseline=json.loads((Path(__file__).parent/'context_probe_results.json').read_text())[seed]
            assert out[-1]['targets']==baseline['targets'] and out[-1]['repos']==baseline['repos']
            assert abs(b[0]-baseline['bits_per_sampled_target'][1])<1e-7
            out[-1]['interpolated_minus_standard']=out[-1].pop('long_minus_short')
            out[-1]['interpolated_wins']=out[-1].pop('long_wins')
        print(out[-1],flush=True)
    a.output.write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__':
    with torch.inference_mode(): main()
