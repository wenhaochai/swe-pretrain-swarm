"""One short synthetic sequence at the pinned trunk's configured dimensions, CPU only."""
import runpy
from pathlib import Path
ns=runpy.run_path(str(Path(__file__).with_name('probe.py')))
torch=ns['torch']; model=ns['model']; torch.set_num_threads(1)
with torch.no_grad():
    m=model.Inkling2Mini();m.init_weights(46211);m.eval(); c=m.c; v=c['vocab']
    assert (v,c['hidden'],c['layers'])==(32768,1024,12)
    ids=torch.randperm(v-16,generator=torch.Generator().manual_seed(1024))[:64].view(1,-1)
    read=model._M(m,None,'cpu',64).eval(); w=m.lm_head.weight
    for mode in ('aligned','row-shift','column-shift'):
        if mode=='row-shift':w.copy_(w.roll(1,0))
        if mode=='column-shift':w.copy_(w.roll(-1,0).roll(1,1))
        z=read.logits(ids); p=z.double().softmax(-1); own=p.gather(-1,ids.unsqueeze(-1))
        if mode=='aligned': ref=z
        if mode=='row-shift': torch.testing.assert_close(z,ref.roll(1,-1),atol=1e-6,rtol=0)
        print(mode,'visible top1',int((z.argmax(-1)==ids).sum()),'of',ids.numel(),'mean visible p',float(own.mean()),'mean peak p',float(p.amax(-1).mean()))
