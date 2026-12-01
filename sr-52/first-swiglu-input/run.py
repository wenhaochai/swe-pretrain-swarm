"""Test gate and value dependence on the entering residual in the first SwiGLU."""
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
            arm=Path(tmp)/str(i);arms.append(arm)
            sys.path.insert(0,str(base/'residual-placement'))
            from study import mixed
            mixed(q/'recipe',arm,True,8)
            edits=[('model.py',str((True,)*4+(False,)*4),str((True,)+(False,)*7)),
                   ('train.py','32768 if tiny else 8_388_608','524288 if tiny else 8_388_608')]
            gate="        g,u = self.gate_up(norm(incoming if self.parallel else x,self.n2)).chunk(2,dim=-1)"
            g,u=('post','pre') if i else ('pre','post')
            split=("        if self.parallel:\n            pre,post=norm(incoming,self.n2),norm(x,self.n2)\n"
                   "            wg,wu=self.gate_up.weight.chunk(2,dim=0)\n"
                   f"            g,u=F.linear({g},wg),F.linear({u},wu)\n        else:\n    "+gate)
            edits.append(('model.py',gate,split))
            for name,old,new in edits:
                path=arm/name;text=path.read_text();assert text.count(old)==1;path.write_text(text.replace(old,new))
            sys.path.insert(0,str(arm));mod=types.ModuleType('probe');exec(compile((arm/'model.py').read_text(),'<arm>','exec'),mod.__dict__);mods.append(mod)
        cfg=dict(vocab=1024,dim=64,heads=4,inter=192,layers=8,context=128);outs=[];grads=[]
        for mod in mods:
            torch.manual_seed(12);net=mod.Net(cfg);x=torch.randint(1024,(2,131));picks=torch.arange(32).repeat(2,1);outs.append(net.head(net.hidden(x[:,:128])).detach());net(x,picks).backward();grads.append(net.blocks[0].o.weight.grad.clone())
        assert not torch.equal(*outs) and not torch.equal(*grads)
        assert [b.parallel for b in net.blocks]==[True]+[False]*7
        # Later blocks remain numerically identical on the same inputs.
        torch.manual_seed(12);control=mods[0].Net(cfg);z=torch.randn(2,128,64)
        with torch.no_grad():
            for k in range(1,8):assert torch.equal(control.blocks[k](z,net.cos,net.sin),net.blocks[k](z,net.cos,net.sin))
        subprocess.run([sys.executable,'-IB',str(q/'pair.py'),*arms,a.fit,a.panel,a.out],check=True)
    rows=json.loads((a.out/'results.json').read_text());prior=json.loads((base/'first-block-layout/factorial.json').read_text())
    for r,ref in zip(rows,prior):
        assert r['seed']==ref['seed'] and r['steps']==384 and r['input_tokens']==98304
        r.update(both_pre=ref['first_parallel'],both_post=ref['all_serial'],order='gate-pre/up-post,gate-post/up-pre')
        stats=[json.loads((a.out/f"{r['seed']}-{k}"/'train_stats.json').read_text()) for k in (0,1)]
        assert all(stats[0][k]==stats[1][k] for k in ('parameters','steps','input_tokens','swa_steps'))
    (a.out/'checked.json').write_text(json.dumps(rows,indent=2)+'\n')


if __name__=='__main__':main()
