"""Freeze late attention gates at per-layer means measured on fit-TRAIN crops."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np
import torch


def main():
    p=argparse.ArgumentParser()
    for name in ('ckpt','fit','panel','out'):p.add_argument(name,type=Path)
    a=p.parse_args(); root=Path(__file__).resolve().parents[1]; code=root/'qwen15-late-gate/recipe'
    sys.path.insert(0,str(code)); import data,model
    torch.set_num_threads(1)
    src=np.memmap(a.fit/'train/tokens.bin',dtype=np.uint32,mode='r'); offsets=np.load(a.fit/'train/offsets.npy'); dec=data.SourceDecoder(str(a.fit/'tokenizer/tokenizer.json'))
    with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
        t=Path(tmp); arm=t/'static';arm.mkdir(); w=t/'weights';w.mkdir(); means=[]
        for name in ('codec.py','model.py','data.py'):
            s=(code/name).read_text()
            if name=='model.py':
                old='gain = 2*torch.sigmoid(F.linear(normalized,self.head_gate).float())'; assert s.count(old)==1
                s=s.replace(old,'gain = self.fixed_gain');old='    return Scorer(net.eval(),';assert s.count(old)==1
                s=s.replace(old,"    gains=json.loads((root/'means.json').read_text()); assert len(gains)==len(net.blocks)-1\n    for block,v in zip(net.blocks[1:],gains): block.fixed_gain=torch.tensor(v,device=device)\n"+old)
            (arm/name).write_text(s)
        for seed in (0,1):
            ck=(a.ckpt/f'{seed}-1').resolve(); net=model.load(ck,'cpu').net; tok=model.CopyTikTok.load(str(ck/'tokenizer.json'))
            windows=data.Windows(data.shard(src,offsets,dec,tok,seed,0,1,128,524288),tok,seed+40523)
            sums=np.zeros(7); counts=np.zeros(7,dtype=int)
            def measure(i):
                def hook(block,inputs):
                    gain=2*torch.sigmoid(torch.nn.functional.linear(model.norm(inputs[0],block.n1),block.head_gate));sums[i]+=gain.double().sum().item();counts[i]+=gain.numel()
                return hook
            hooks=[b.register_forward_pre_hook(measure(i)) for i,b in enumerate(net.blocks[1:])]
            with torch.no_grad():
                for _ in range(64):net.hidden(torch.from_numpy(windows.batch(2,128)[0][:,:128]))
            for hook in hooks:hook.remove()
            assert np.all(counts==128*128); vals=(sums/counts).tolist();assert all(0<v<2 for v in vals);means.append(vals)
            (w/f'{seed}-0').symlink_to(ck,target_is_directory=True); dst=w/f'{seed}-1';dst.mkdir()
            for f in ('model.pt','tokenizer.json','config.json','train_stats.json'):(dst/f).symlink_to(ck/f)
            (dst/'means.json').write_text(json.dumps(vals))
        subprocess.run([sys.executable,'-IB',str(root/'qwen15-parallel/pair.py'),code,arm,a.fit,a.panel,a.out,'--steps','384','--frozen',w],check=True)
    rows=json.loads((a.out/'results.json').read_text());refs=json.loads((root/'late-gate-bypass/results.json').read_text());assert len(rows)==len(refs)==2
    for r,ref,vs in zip(rows,refs,means):
        assert r['bpb'][0]==ref['bpb'][0] and all(r[k]==ref[k] for k in ('seed','steps','bytes','draws','repos'))
        r.update(fit_crop_count=128,mean_gain_range=[min(vs),max(vs)],unit_gain_bpb=ref['bpb'][1])
    (a.out/'checked.json').write_text(json.dumps(rows,indent=2)+'\n')


if __name__=='__main__':main()
