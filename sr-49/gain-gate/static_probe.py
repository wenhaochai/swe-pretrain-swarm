"""Compare frozen dynamic gates with training-only mean gains folded into the output weights."""
import argparse, json, os, subprocess, sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F


@torch.no_grad()
def main():
    p=argparse.ArgumentParser(description=__doc__)
    for k in ('fit','gain_run','scratch'): p.add_argument(k,type=Path)
    a=p.parse_args(); root=a.scratch.resolve(); root.mkdir(); code=a.gain_run.resolve()/'1'; torch.set_num_threads(1)
    sys.path.insert(0,str(code)); from model import load,norm
    from data import SourceDecoder,shard,Windows
    from codec import CopyTikTok
    src=np.memmap(a.fit/'train/tokens.bin',dtype=np.uint32,mode='r'); off=np.load(a.fit/'train/offsets.npy',allow_pickle=False)
    dec=SourceDecoder(str(a.fit/'tokenizer/tokenizer.json')); log=[]
    for seed in (0,1):
        orig=a.gain_run.resolve()/'checkpoints'/f'{seed}-1'; m=load(orig,'cpu'); tok=CopyTikTok.load(str(orig/'tokenizer.json'))
        docs=shard(src,off,dec,tok,seed,0,1,128,32768); windows=Windows(docs,tok,seed+701)
        sums=[torch.zeros(b.h,dtype=torch.float64) for b in m.net.blocks]
        def recorder(i):
            def collect(b,args):
                v=2*torch.sigmoid(F.linear(norm(args[0],b.n1),b.head_gate).float()); sums[i].add_(v.double().sum((0,1)))
            return collect
        handles=[b.register_forward_pre_hook(recorder(i)) for i,b in enumerate(m.net.blocks)]
        for _ in range(64):
            rows,_=windows.batch(2,128); x=torch.from_numpy(rows[:,:128]); m.net.hidden(x)
        for h in handles: h.remove()
        means=torch.stack(sums).float()/(128*128)
        assert torch.isfinite(means).all() and bool(((means>0)&(means<2)).all())
        for b,v in zip(m.net.blocks,means):
            scale=v.repeat_interleave(b.o.in_features//b.h); inp=torch.linspace(-.75,.75,b.o.in_features)
            expect=b.o(inp*scale); b.o.weight.mul_(scale[None]); b.head_gate.zero_(); torch.testing.assert_close(b.o(inp),expect,rtol=1e-5,atol=1e-6)
        # Same gate graph at evaluation: zero gate logits give exactly unit gain.
        dst=root/f'{seed}-1'; dst.mkdir(); torch.save(m.net.state_dict(),dst/'model.pt')
        for name in ('config.json','tokenizer.json'): (dst/name).symlink_to(orig/name)
        (root/f'{seed}-0').symlink_to(orig,target_is_directory=True)
        log.append(dict(seed=seed,windows=128,fit_input_tokens=16384,min_mean=float(means.min()),max_mean=float(means.max())))
    repo=Path(__file__).resolve().parents[2]; previous=json.loads((a.gain_run/'gain8.json').read_text()); out=root/'raw.json'
    subprocess.run([sys.executable,'-IB',str(repo/'checks/sr-49-qwen-head-gate/fresh_panel.py'),str(code),str(code),str(root),str(out)],env=dict(os.environ,OPENBLAS_NUM_THREADS='1'),check=True)
    rec=json.loads(out.read_text())
    for i,r in enumerate(rec):
        assert abs(r['control']-previous[i]['gated'])<1e-8 and r['targets']==previous[i]['targets']
        r['dynamic']=r.pop('control'); r['static_mean']=r.pop('gated'); r['static_wins']=r.pop('wins'); r['calibration']=log[i]
    (root/'results.json').write_text(json.dumps(rec,indent=2)+'\n')


if __name__=='__main__': main()
