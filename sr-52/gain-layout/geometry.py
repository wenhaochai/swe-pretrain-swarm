"""Measure residual direction before and after the attention addition (TRAIN only)."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import types

import numpy as np
import torch
from torch.nn.functional import cosine_similarity


@torch.no_grad()
def main():
    p=argparse.ArgumentParser()
    for k in ('unity','gain','panel','out'):p.add_argument(k,type=Path)
    a=p.parse_args(); q=Path(__file__).resolve().parents[1]/'qwen15-parallel/recipe';sys.path[:0]=[str(q),'/task']
    from codec import CopyTikTok
    from data import SourceDecoder
    from nanotb import score
    from nanotb.appl import decode_offsets
    torch.set_num_threads(1); dec=SourceDecoder('/data/tokenizer/tokenizer.json'); src=np.memmap('/data/train/tokens.bin',mode='r',dtype='uint32'); off=np.load('/data/train/offsets.npy'); rows=[]
    for seed in (0,1):
        checkpoint=a.unity/f'{seed}-0';tok=CopyTikTok.load(str(checkpoint/'tokenizer.json')); windows=[];rng=np.random.default_rng(52)
        for idx in np.load(a.panel/'eval_ids.npy'):
            lo,hi=off[idx];hi-=int(src[hi-1]==dec.eos_id);text=b''.join(map(dec.pb.__getitem__,src[lo:hi].tolist())).decode();ids=tok.encode(text)
            spans=score.tool_args_spans(text,score.tool_call_spans(text,score.assistant_spans(text)))
            pos=np.flatnonzero(score.model_output_mask(text,decode_offsets(types.SimpleNamespace(detokenize=tok.decode),ids,text),spans));j=int(rng.choice(pos[pos>=128]));windows.append(ids[j-128:j])
        x=torch.tensor(windows);assert x.shape==(48,128)
        for gain,source in ((1,a.unity),(8,a.gain)):
            for arm in (0,1):
                code=(q/'model.py').read_text() if arm else subprocess.check_output(['git','-C',str(q),'show','844d60e:sr-48/qwen15-control/model.py'],text=True)
                assert code.count('z=self.embed(x)')==1;code=code.replace('z=self.embed(x)',f'z={gain}*self.embed(x)');mod=types.ModuleType('probe');exec(compile(code,'<layout>','exec'),mod.__dict__)
                dst=source/f'{seed}-{arm}';cfg=json.loads((dst/'config.json').read_text());assert (dst/'tokenizer.json').read_bytes()==(checkpoint/'tokenizer.json').read_bytes();torch.manual_seed(seed);net=mod.Net(cfg).eval()
                for fitted in (False,True):
                    if fitted:net.load_state_dict(torch.load(dst/'model.pt',weights_only=True))
                    def hook(block,args): block.enter=args[0]
                    def record(block):
                        def capture(_,args,out):
                            z=block.enter; vals.append(cosine_similarity(z,z+out,dim=-1).mean().item()); last.append(cosine_similarity(z[:,-1],(z+out)[:,-1],dim=-1).mean().item())
                        return capture
                    vals=[];last=[];hooks=[]
                    for b in net.blocks:hooks.extend((b.register_forward_pre_hook(hook),b.o.register_forward_hook(record(b))))
                    net.hidden(x)
                    for h in hooks:h.remove()
                    assert len(vals)==8;rows.append(dict(seed=seed,gain=gain,parallel=bool(arm),fitted=fitted,windows=48,cos_by_layer=vals,final_position_cos_by_layer=last))
    with a.out.open('x') as f:json.dump(rows,f,indent=2);f.write('\n')


if __name__=='__main__': main()
