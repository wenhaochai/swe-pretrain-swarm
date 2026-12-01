"""Fit the missing ungated serial cell of the order-by-gate factorial."""
import argparse, json, os, subprocess, sys
from pathlib import Path


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('fit','plain','gated','serial_gated','scratch'): p.add_argument(name,type=Path)
    a=p.parse_args(); here=Path(__file__).resolve().parent; repo=here.parents[1]; prior=a.plain.resolve()
    root=a.scratch.resolve(); root.mkdir(); ck=root/'checkpoints'; ck.mkdir(); serial=root/'serial'; serial.mkdir(); control=prior/'plain'
    assert (control/'model.py').read_bytes()==(repo/'sr-52/qwen15-parallel/recipe/model.py').read_bytes()
    for name in ('train.py','data.py','codec.py','model.py'):
        data=(control/name).read_bytes()
        if name=='model.py':
            ffn=b'        g,u = self.gate_up(norm(x,self.n2)).chunk(2,dim=-1)\n'
            down=b'        branch = self.down(F.silu(g)*u)'
            assert data.count(ffn)==data.count(down)==1 and data.index(ffn)<data.index(b'        x = x + self.o(attention')<data.index(down)
            data=data.replace(ffn,b'').replace(down,ffn+down)
        (serial/name).write_bytes(data)
    env=dict(os.environ,OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',RAYON_NUM_THREADS='1',CUDA_VISIBLE_DEVICES=''); stats=[]
    for seed in (0,1):
        ref=prior/'checkpoints'/f'{seed}-0'; d=ck/f'{seed}-1'; (ck/f'{seed}-0').symlink_to(ref,target_is_directory=True)
        subprocess.run([sys.executable,'-IB',str(serial/'train.py'),'--data',str(a.fit.resolve()),'--out',str(d),'--smoke','--steps','384','--seed',str(seed)],check=True,env=env)
        st,old=[json.loads((path/'train_stats.json').read_text()) for path in (d,ref)]
        assert all(st[k]==old[k] for k in ('seed','parameters','steps','input_tokens','swa_steps','batch_digest'))
        assert st['steps']==384 and st['input_tokens']==98304
        assert all((d/n).read_bytes()==(ref/n).read_bytes() for n in ('config.json','tokenizer.json')); stats.append(st)
    (root/'stats.json').write_text(json.dumps(stats,indent=2)+'\n')
    for seed in (0,1):
        subprocess.run([sys.executable,'-IB',str(here/'interaction.py'),str(prior),str(a.gated),str(a.serial_gated),str(root),str(root/f'seed{seed}.json'),'--seed',str(seed)],env=env,check=True)


if __name__=='__main__': main()
