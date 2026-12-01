"""Cross the late gates with sr-50's fixed unigram bias on matched TRAIN draws."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile

import torch


def main():
    p=argparse.ArgumentParser()
    for name in ('fit','panel','out','no_bias'):p.add_argument(name,type=Path)
    a=p.parse_args();root=Path(__file__).resolve().parents[1];plain=root/'qwen15-parallel';gate=root/'qwen15-late-gate'
    def peer(name):return subprocess.check_output(['git','-C',str(root),'show',f'ed6c6857:sr-50/qwen-unigram-head/recipe/{name}'],text=True)
    with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
        arms=[]
        for base in (plain,gate):
            arm=Path(tmp)/base.name;arm.mkdir();arms.append(arm)
            for f in ('train.py','model.py','codec.py','data.py'):
                s=(base/'recipe'/f).read_text()
                if f=='model.py':
                    line="        self.head = nn.Linear(d,c['vocab'],bias=False)";added="\n        self.head.bias = nn.Parameter(torch.zeros(c['vocab']),requires_grad=False)"
                    assert s.count(line)==1 and peer(f)==(plain/'recipe'/f).read_text().replace(line,line+added);s=s.replace(line,line+added)
                elif f=='train.py':
                    s=peer(f)
                    for old,new in [('dim=64 if tiny','dim=128 if tiny'),('heads=4 if tiny','heads=2 if tiny'),('inter=192 if tiny','inter=384 if tiny'),('layers=2 if tiny','layers=8 if tiny'),('32768 if tiny else 8_388_608','524288 if tiny else 8_388_608')]:
                        assert s.count(old)==1;s=s.replace(old,new)
                (arm/f).write_text(s)
        subprocess.run([sys.executable,'-IB',str(plain/'pair.py'),*arms,a.fit,a.panel,a.out,'--steps','384'],check=True)
    prior=json.loads((root/'late-gate-horizon/results.json').read_text());rows=json.loads((a.out/'results.json').read_text());assert len(prior)==len(rows)==2
    for r,ref in zip(rows,prior):
        assert all(r[k]==ref[k] for k in ('seed','steps','bytes','draws','repos','input_tokens'))
        biases=[]
        for i in (0,1):
            d=f"{r['seed']}-{i}"
            for f in ('config.json','tokenizer.json'):assert (a.out/d/f).read_bytes()==(a.no_bias/d/f).read_bytes()
            assert json.loads((a.out/d/'train_stats.json').read_text())['swa_steps']==ref['swa_steps']
            biases.append(torch.load(a.out/d/'model.pt',map_location='cpu',weights_only=True)['head.bias'])
        assert torch.equal(*biases) and biases[0].std()>0 and biases[0].mean().abs()<1e-5
        r['no_bias_bpb']=ref['bpb'];r['gate_effect_change']=r['delta']-ref['delta']
    (a.out/'checked.json').write_text(json.dumps(rows,indent=2)+'\n')


if __name__=='__main__':main()
