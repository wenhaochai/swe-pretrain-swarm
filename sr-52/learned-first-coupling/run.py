"""Learn a single zero-initialized attention-to-FFN coupling in block one."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import types
import torch


def main():
    p=argparse.ArgumentParser()
    for k in ('fit','panel','out'):p.add_argument(k,type=Path)
    p.add_argument("--channelwise",action="store_true")
    a=p.parse_args();base=Path(__file__).resolve().parents[1];q=base/'qwen15-parallel';torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
        arms=[];mods=[]
        for i in (0,1):
            arm=Path(tmp)/str(i);arms.append(arm)
            sys.path.insert(0,str(base/'residual-placement'))
            from study import mixed
            mixed(q/'recipe',arm,True,8)
            edits=[('model.py',str((True,)*4+(False,)*4),str((True,)+(False,)*7)),
                   ('train.py','32768 if tiny else 8_388_608','524288 if tiny else 8_388_608')]
            if i:
                edits += [('model.py','        self.n = nn.Parameter(torch.ones(d))',
                           f"        self.blocks[0].coupling = nn.Parameter(torch.zeros({'d' if a.channelwise else '()'}))\n        self.n = nn.Parameter(torch.ones(d))"),
                          ('model.py','x = x + self.o(attention(', 'a = self.o(attention('),
                          ('model.py','        g,u = self.gate_up(norm(incoming if self.parallel else x,',
                           '        x = x + a\n        g,u = self.gate_up(norm(incoming + self.coupling*a if self.parallel else x,')]
            for name,old,new in edits:
                path=arm/name;text=path.read_text();assert text.count(old)==1;path.write_text(text.replace(old,new))
            sys.path.insert(0,str(arm));mod=types.ModuleType('probe');exec(compile((arm/'model.py').read_text(),'<arm>','exec'),mod.__dict__);mods.append(mod)
        cfg=dict(vocab=1024,dim=64,heads=4,inter=192,layers=8,context=128);outs=[];grads=[]
        for mod in mods:
            torch.manual_seed(12);net=mod.Net(cfg);x=torch.randint(1024,(2,131));picks=torch.arange(32).repeat(2,1);outs.append(net.head(net.hidden(x[:,:128])).detach());net(x,picks).backward();grads.append(net.blocks[0].o.weight.grad.clone())
        assert torch.equal(*outs) and torch.equal(*grads)
        assert torch.count_nonzero(net.blocks[0].coupling)==0 and net.blocks[0].coupling.grad.abs().sum()>0
        assert net.blocks[0].coupling.numel()==(64 if a.channelwise else 1)
        assert [b.parallel for b in net.blocks]==[True]+[False]*7
        # Later blocks remain numerically identical on the same inputs.
        torch.manual_seed(12);control=mods[0].Net(cfg);z=torch.randn(2,128,64)
        with torch.no_grad():
            for k in range(1,8):assert torch.equal(control.blocks[k](z,net.cos,net.sin),net.blocks[k](z,net.cos,net.sin))
        subprocess.run([sys.executable,'-IB',str(q/'pair.py'),*arms,a.fit,a.panel,a.out],check=True)
    rows=json.loads((a.out/'results.json').read_text());prior=json.loads((base/'first-block-layout/factorial.json').read_text())
    for r,ref in zip(rows,prior):
        assert r['seed']==ref['seed'] and r['bpb'][0]==ref['first_parallel'];r['serial_bpb']=ref['all_serial']
        state=torch.load(a.out/f"{r['seed']}-1"/'model.pt',map_location='cpu',weights_only=True);c=state['blocks.0.coupling']
        if a.channelwise:
            r['swa_channels']=dict(min=c.min().item(),max=c.max().item(),mean=c.mean().item(),rms=c.square().mean().sqrt().item(),positive=int((c>0).sum()),count=c.numel())
            scalar=json.loads((Path(__file__).parent/'results.json').read_text())[r['seed']];assert scalar['bpb'][0]==r['bpb'][0];r['prior_scalar_bpb']=scalar['bpb'][1]
        else:r['swa_coupling']=c.item()
    (a.out/'checked.json').write_text(json.dumps(rows,indent=2)+'\n')


if __name__=='__main__':main()
