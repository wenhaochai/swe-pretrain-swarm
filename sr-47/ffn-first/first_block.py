"""Train-only comparison: isolate the first block or the other seven."""
import argparse
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import torch
sys.path.append('/task')
from nanotb import score


def run(control, full, fixture, out, later_only=False, parallel_ref=None, upper_ref=None):
    code = out/'code'
    shutil.copytree(control, code, ignore=shutil.ignore_patterns('__pycache__'))
    p = code/'model.py'
    base = p.read_text()
    other = (full/'model.py').read_text().split('class Block(nn.Module):',1)[1].split('class Net(nn.Module):',1)[0]
    forward = other[other.index('    def forward('):]
    old = "Block(d,h,c['inter']) for _ in range(c['layers'])"
    assert base.count(old) == 1
    if upper_ref is not None:
        base = (full/'model.py').read_text()
        assert base.count(old)==1
    if parallel_ref is not None or upper_ref is not None:
        old_input = '        x = x + (norm(branch) if POST_FFN_RMS else branch)'
        proj = 'self.qkv(norm(x,self.n1))'
        assert forward.count(old_input)==forward.count(proj)==1
        forward = forward.replace(old_input,'        original = x\n'+old_input).replace(proj,'self.qkv(norm(original,self.n1))')
    mask = "j > 0" if later_only else "j == 0"
    p.write_text(base.replace('class Net(nn.Module):','class FFNFirstBlock(Block):\n'+forward+'class Net(nn.Module):').replace(old,f"(FFNFirstBlock if {mask} else Block)(d,h,c['inter']) for j in range(c['layers'])"))
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='', OPENBLAS_NUM_THREADS='1', OMP_NUM_THREADS='1')
    torch.set_num_threads(1)
    for seed in (53,79):
        ck = out/str(seed)
        subprocess.run([sys.executable,'-IB',str(code/'train.py'),'--smoke','--steps','320','--seed',str(seed),'--data',str(fixture/'input'),'--out',str(ck)],env=env,check=True)
        ref = fixture/f'{seed}-0'
        for f in ('config.json','tokenizer.json'):
            assert (ck/f).read_bytes()==(ref/f).read_bytes()
        a,b = [json.loads((d/'train_stats.json').read_text()) for d in (ck,ref)]
        assert all(a[k]==b[k] for k in ('steps','input_tokens','seed','parameters','swa_steps'))
        r = score.worker(str(code),str(ck),str(fixture/'held.jsonl'),0,1,str(ck/'score.json'),device=torch.device('cpu'))
        s,t = [json.loads((fixture/f'{seed}-{i}'/'score.json').read_text()) for i in (0,1)]
        assert r['bytes_args']==s['bytes_args']==t['bytes_args']==58298 and r['causal']['ok'] and not r['offset_failures'] and not r['roundtrip_failures']
        baseline, partial, all_blocks = [v['bits_args']/v['bytes_args'] for v in (s,r,t)]
        if upper_ref is not None:
            d = upper_ref/str(seed)
            for f in ('config.json','tokenizer.json'):
                assert (ck/f).read_bytes()==(d/f).read_bytes()
            u = json.loads((d/'train_stats.json').read_text())
            assert all(u[k]==a[k] for k in ('steps','input_tokens','seed','parameters','swa_steps'))
            prev = json.loads((d/'score.json').read_text())
            assert prev['bytes_args']==r['bytes_args']
            parent = prev['bits_args']/prev['bytes_args']
            print(json.dumps(dict(seed=seed,parent=parent,combined=partial,all_serial=all_blocks,vs_parent=partial-parent,vs_all_serial=partial-all_blocks)),flush=True)
            continue
        if parallel_ref is not None:
            refdir = parallel_ref/str(seed)
            for f in ('config.json','tokenizer.json'):
                assert (refdir/f).read_bytes()==(ck/f).read_bytes()
            serial = json.loads((refdir/'score.json').read_text())
            assert serial['bytes_args']==r['bytes_args']
            first = serial['bits_args']/serial['bytes_args']
            print(json.dumps(dict(seed=seed,baseline=baseline,parallel=partial,serial_first=first,recovered=(baseline-partial)/(baseline-first))),flush=True)
            continue
        print(json.dumps({'seed':seed,'baseline':baseline,('later' if later_only else 'first'):partial,'full':all_blocks,'recovered':(baseline-partial)/(baseline-all_blocks)}),flush=True)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    for k in ('control','full','fixture','out'):
        p.add_argument(k,type=Path)
    g = p.add_mutually_exclusive_group()
    g.add_argument('--later-only',action='store_true')
    g.add_argument('--parallel-ref',type=Path,help='first-block serial reference run; use parallel branches in block 1')
    g.add_argument('--upper-ref',type=Path,help='parallel-first result directory; switch upper blocks to FFN-first')
    run(**vars(p.parse_args()))
