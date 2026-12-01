"""Test a shared attention-output gate in just the first parallel block."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def replace(s, before, after):
    assert s.count(before)==1, before
    return s.replace(before,after)


def main(blocks=(0,)):
    ap=argparse.ArgumentParser()
    for field in ('fit','panel','out'): ap.add_argument(field,type=Path)
    ap.add_argument('--confirm-frozen',type=Path,help='frozen checkpoint root for the separate confirmation panel')
    a=ap.parse_args(); here=Path(__file__).resolve().parent; q=here.parent/'qwen15-parallel'
    with tempfile.TemporaryDirectory(dir='/tmp') as tmp:
        arms=[]
        for gate in (False,True):
            arm=Path(tmp)/str(int(gate)); arm.mkdir(); arms.append(arm)
            for name in ('model.py','train.py','codec.py','data.py'):
                s=(q/'recipe'/name).read_text()
                if name=='train.py':
                    for old,new in [('dim=64 if tiny','dim=128 if tiny'),('heads=4 if tiny','heads=2 if tiny'),('inter=192 if tiny','inter=384 if tiny'),('layers=2 if tiny','layers=8 if tiny'),('32768 if tiny else 8_388_608','524288 if tiny else 8_388_608')]:
                        s=replace(s,old,new)
                if name=='model.py' and gate:
                    gates=''.join(f'        self.blocks[{i}].head_gate = nn.Parameter(torch.zeros(1,d))\n' for i in blocks)
                    s=replace(s,'        self.n = nn.Parameter',gates+'        self.n = nn.Parameter')
                    s=replace(s,'q,k,v = self.qkv(norm(x,self.n1))','normalized = norm(x,self.n1)\n        q,k,v = self.qkv(normalized)')
                    s=replace(s,'x = x + self.o(attention(rope(norm(q,self.nq)),rope(norm(k,self.nk)),v))','a = attention(rope(norm(q,self.nq)),rope(norm(k,self.nk)),v)\n        if hasattr(self,"head_gate"):\n            gain = 2*torch.sigmoid(F.linear(normalized,self.head_gate).float())\n            a = a*gain.to(a.dtype)\n        x = x + self.o(a)')
                (arm/name).write_text(s)
        subprocess.run([sys.executable,'-IB',str(q/'pair.py'),*arms,a.fit,a.panel,a.out,'--steps','128',*(['--frozen',a.confirm_frozen] if a.confirm_frozen else [])],check=True)
    rows=json.loads((a.out/'results.json').read_text()); refs=json.loads((here.parent/'head-width-transfer/results.json').read_text())
    assert len(rows)==len(refs)==2
    for row,ref in zip(rows,refs):
        if a.confirm_frozen: assert row['bytes']==769962
        else: assert row['bpb'][0]==ref['bpb'][1] and row['bytes']==ref['bytes']
        for k in ('seed','steps','repos','draws','input_tokens'): assert row[k]==ref[k]
        stats=[json.loads(((a.confirm_frozen or a.out)/f"{row['seed']}-{i}"/'train_stats.json').read_text()) for i in (0,1)]
        assert all(s['swa_steps']==ref['swa_steps'] for s in stats)
        assert [s['parameters'] for s in stats]==[ref['parameters'],ref['parameters']+128*len(blocks)]
    (a.out/'checked.json').write_text(json.dumps(rows,indent=2)+'\n')


if __name__=='__main__': main()
