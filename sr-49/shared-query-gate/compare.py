"""Compare a learned scalar attention gain per token with independent gains per head."""
import argparse, importlib.util, json, os, subprocess, sys
from pathlib import Path
import torch


def module(path,name):
    spec=importlib.util.spec_from_file_location(name,path); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('fit','gain_run','scratch'): p.add_argument(key,type=Path)
    p.add_argument('--unit-gain',action='store_true',help='use the original unit-gain depth comparison as reference')
    a=p.parse_args(); prior=a.gain_run.resolve(); root=a.scratch.resolve(); root.mkdir(); code=root/'shared'; code.mkdir(); ck=root/'checkpoints'; ck.mkdir()
    source=prior/'1'; repo=Path(__file__).resolve().parents[2]
    for name in ('codec.py','data.py','model.py','train.py'):
        s=(source/name).read_text()
        if name=='model.py':
            assert ('z=self.embed(x)' if a.unit_gain else 'z=8*self.embed(x)') in s
            assert s.count('torch.zeros(h,d)')==1
            s=s.replace('torch.zeros(h,d)','torch.zeros(1,d)')
        (code/name).write_text(s)
    sys.path.insert(0,str(code)); torch.set_num_threads(1)
    cfg=json.loads((prior/'checkpoints/0-1/config.json').read_text()); nets=[]
    for folder in (source,code):
        mod=module(folder/'model.py',folder.name); torch.manual_seed(49); nets.append(mod.Net(cfg))
    for (n,w),(k,v) in zip(nets[0].named_parameters(),nets[1].named_parameters(),strict=True):
        assert n==k
        if not n.endswith('head_gate'): assert torch.equal(w,v)
    rows=torch.randint(cfg['vocab'],(2,131)); pick=torch.arange(32)[None,:].expand(2,-1)
    for m in nets: m(rows,pick).backward()
    assert torch.equal(nets[0].hidden(rows[:,:128]),nets[1].hidden(rows[:,:128]))
    for b,c in zip(nets[0].blocks,nets[1].blocks):
        assert c.head_gate.grad.norm()>0
        torch.testing.assert_close(c.head_gate.grad,b.head_gate.grad.sum(0,keepdim=True),rtol=3e-5,atol=3e-7)
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',RAYON_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
    for seed in (0,1):
        old=prior/'checkpoints'/f'{seed}-1'; dst=ck/f'{seed}-1'; (ck/f'{seed}-0').symlink_to(old,target_is_directory=True)
        subprocess.run([sys.executable,'-IB',str(code/'train.py'),'--smoke','--steps','384','--data',str(a.fit),'--out',str(dst),'--seed',str(seed)],check=True,env=env)
        st,ref=(json.loads((d/'train_stats.json').read_text()) for d in (dst,old))
        for k in ('steps','input_tokens','swa_steps','seed'): assert st[k]==ref[k]
        assert ref['parameters']-st['parameters']==cfg['layers']*cfg['dim']*(cfg['heads']-1)
        assert (dst/'tokenizer.json').read_bytes()==(old/'tokenizer.json').read_bytes()
    subprocess.run([sys.executable,'-IB',str(repo/'checks/sr-49-qwen-head-gate/fresh_panel.py'),str(source),str(code),str(ck),str(root/'raw.json')],check=True,env=env)
    reference='results.json' if a.unit_gain else 'gain8.json'
    out=json.loads((root/'raw.json').read_text()); refs=json.loads((prior/reference).read_text())
    for r,ref in zip(out,refs,strict=True):
        assert r['targets']==ref['targets'] and abs(r['control']-ref['gated'])<1e-7
        r['per_head']=r.pop('control'); r['shared']=r.pop('gated'); r['shared_wins']=r.pop('wins'); r['ungated']=ref['control']; r['shared_minus_ungated']=r['shared']-r['ungated']
    (root/'results.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__': main()
