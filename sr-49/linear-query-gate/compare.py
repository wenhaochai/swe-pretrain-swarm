"""Replace a bounded sigmoid gate with its tangent at initialization."""
import argparse, importlib.util, json, os, subprocess, sys
from pathlib import Path
import torch


def network(folder,cfg):
    spec=importlib.util.spec_from_file_location(folder.name,folder/'model.py'); m=importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
    torch.manual_seed(49); return m.Net(cfg)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for key in ('fit','unit_shared_run','scratch'): p.add_argument(key,type=Path)
    p.add_argument('--train-clipped',action='store_true',help='use the prior linear run as control; fit a hard-bounded linear gate')
    a=p.parse_args(); prior=a.unit_shared_run.resolve(); root=a.scratch.resolve(); root.mkdir(); ck=root/'checkpoints'; ck.mkdir()
    control,arm=('linear','trained_clipped') if a.train_clipped else ('sigmoid','linear')
    src=prior/('linear' if a.train_clipped else 'shared'); dst=root/arm; dst.mkdir()
    repo=Path(__file__).resolve().parents[2]
    for name in ('codec.py','data.py','model.py','train.py'):
        s=(src/name).read_text()
        if name=='model.py':
            assert 'z=self.embed(x)' in s and 'torch.zeros(1,d)' in s and 'POST_FFN_RMS = False' in s
            tangent='1 + 0.5 * F.linear(normalized,self.head_gate).float()'
            old,new=(tangent,'('+tangent+').clamp(0,2)') if a.train_clipped else ('2 * torch.sigmoid(F.linear(normalized,self.head_gate).float())',tangent)
            assert s.count(old)==1; s=s.replace(old,new)
        (dst/name).write_text(s)
    sys.path.insert(0,str(src)); torch.set_num_threads(1)
    cfg=json.loads((prior/'checkpoints/0-1/config.json').read_text()); att,linear=[network(d,cfg) for d in (src,dst)]
    x=torch.randint(cfg['vocab'],(2,131)); picks=torch.randperm(128)[:32].expand(2,-1)
    assert torch.equal(att.hidden(x[:,:128]),linear.hidden(x[:,:128])); losses=[m(x,picks) for m in (att,linear)]; assert torch.equal(*losses)
    for loss in losses: loss.backward()
    for (n,u),(k,v) in zip(att.named_parameters(),linear.named_parameters(),strict=True):
        assert n==k and torch.equal(u,v)
        if n.endswith('head_gate'): assert u.grad.norm()>0 and v.grad.norm()>0
        assert torch.equal(u.grad,v.grad),n
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',RAYON_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
    for seed in (0,1):
        ref=prior/'checkpoints'/f'{seed}-1'; path=ck/f'{seed}-1'; (ck/f'{seed}-0').symlink_to(ref,target_is_directory=True)
        subprocess.run([sys.executable,'-IB',str(dst/'train.py'),'--smoke','--steps','384','--seed',str(seed),'--data',str(a.fit),'--out',str(path)],env=env,check=True)
        for name in ('tokenizer.json','config.json'): assert (ref/name).read_bytes()==(path/name).read_bytes()
        pair=[json.loads((d/'train_stats.json').read_text()) for d in (ref,path)]
        for k in ('seed','steps','input_tokens','parameters','swa_steps'): assert pair[0][k]==pair[1][k]
    subprocess.run([sys.executable,'-IB',str(repo/'checks/sr-49-qwen-head-gate/fresh_panel.py'),str(src),str(dst),str(ck),str(root/'raw.json')],check=True,env=env)
    previous='sr-49/linear-query-gate/results.json' if a.train_clipped else 'sr-49/shared-query-gate/unit-results.json'
    out=json.loads((root/'raw.json').read_text()); refs=json.loads((repo/previous).read_text())
    for r,b in zip(out,refs,strict=True):
        for k in ('seed','repos','targets','nbytes'): assert r[k]==b[k]
        r[control]=r.pop('control'); r[arm]=r.pop('gated'); r[arm+'_wins']=r.pop('wins')
        assert abs(r[control]-b['linear' if a.train_clipped else 'shared'])<1e-7; r['ungated']=b['ungated']
    (root/'results.json').write_text(json.dumps(out,indent=2)+'\n')


if __name__=='__main__': main()
