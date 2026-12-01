"""Restore only a surrogate FFN-to-attention gradient in parallel block one."""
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
    a=p.parse_args();base=Path(__file__).resolve().parents[1];q=base/'qwen15-parallel';torch.set_num_threads(1)
    with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
        arms=[];mods=[]
        for i in (0,1):
            arm=Path(tmp)/str(i);arm.mkdir();arms.append(arm)
            for name in ('codec.py','data.py','train.py','model.py'):
                s=subprocess.check_output(['git','-C',str(q),'show',f'844d60e:sr-48/qwen15-control/{name}'],text=True)
                edits=[]
                if name=='train.py': edits=[('layers=2 if tiny else 8','layers=8'),('32768 if tiny else 8_388_608','524288 if tiny else 8_388_608')]
                if name=='model.py':
                    blocks="self.blocks = nn.ModuleList(Block(d,h,c['inter']) for _ in range(c['layers']))"
                    ff="x + (a - a.detach())" if i else "x"
                    edits=[('x = x + self.o(attention(', 'a = self.o(attention('),('g,u = self.gate_up(norm(x,self.n2))',f"ff = {ff} if getattr(self,'first',False) else x + a\n        x = x + a\n        g,u = self.gate_up(norm(ff,self.n2))"),(blocks,blocks+'\n        self.blocks[0].first = True')]
                for old,new in edits:assert s.count(old)==1;s=s.replace(old,new)
                (arm/name).write_text(s)
            sys.path.insert(0,str(arm));mod=types.ModuleType('probe');exec(compile((arm/'model.py').read_text(),'<arm>','exec'),mod.__dict__);mods.append(mod)
        cfg=dict(vocab=1024,dim=64,heads=4,inter=192,layers=8,context=128);outs=[];grads=[]
        for mod in mods:
            torch.manual_seed(12);net=mod.Net(cfg);x=torch.randint(1024,(2,131));picks=torch.arange(32).repeat(2,1);outs.append(net.head(net.hidden(x[:,:128])).detach());net(x,picks).backward();grads.append(net.blocks[0].o.weight.grad.clone())
        assert torch.equal(*outs) and not torch.equal(*grads)
        subprocess.run([sys.executable,'-IB',str(q/'pair.py'),*arms,a.fit,a.panel,a.out],check=True)
    rows=json.loads((a.out/'results.json').read_text());prior=json.loads((base/'first-block-layout/factorial.json').read_text())
    for r,ref in zip(rows,prior):
        assert r['seed']==ref['seed'] and r['bpb'][0]==ref['first_parallel'];r['serial_bpb']=ref['all_serial']
    (a.out/'checked.json').write_text(json.dumps(rows,indent=2)+'\n')


if __name__=='__main__':main()
