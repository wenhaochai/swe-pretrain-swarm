"""Complete the 2x2 block-order pilot, using the registered uniform endpoints."""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def mixed(base, dst, first_parallel):
    dst.mkdir()
    for name in ('codec.py','data.py','train.py'): shutil.copyfile(base/name,dst/name)
    text=(base/'model.py').read_text()
    gate='        g,u = self.gate_up(norm(x,self.n2)).chunk(2,dim=-1)'
    att='        x = x + self.o(attention(rope(norm(q,self.nq)),rope(norm(k,self.nk)),v))'
    blocks="        self.blocks = nn.ModuleList(Block(d,h,c['inter']) for _ in range(c['layers']))"
    mods=[(gate+'\n'+att,'        incoming = x\n'+att+'\n'+gate.replace('norm(x,','norm(incoming if self.parallel else x,')),(blocks,blocks+f"\n        assert len(self.blocks)==2\n        for b,parallel in zip(self.blocks,({first_parallel},{not first_parallel})): b.parallel=parallel")]
    for old,new in mods:
        assert text.count(old)==1; text=text.replace(old,new)
    (dst/'model.py').write_text(text)


def run(fit,panel,out):
    parent=Path(__file__).resolve().parent.parent/'qwen15-parallel'
    with tempfile.TemporaryDirectory(prefix='sr52-mixed-',dir='/tmp') as tmp:
        arms=[Path(tmp)/x for x in ('ps','sp')]
        for arm,first in zip(arms,(True,False)): mixed(parent/'recipe',arm,first)
        subprocess.run([sys.executable,'-IB',str(parent/'pair.py'),*arms,fit,panel,out],check=True)
    both=json.loads((parent/'results.json').read_text()); mixed_rows=json.loads((out/'results.json').read_text()); summary=[]
    for base,mix in zip(both,mixed_rows):
        for k in ('seed','input_tokens','draws','bytes','repos'): assert base[k]==mix[k]
        ss,pp=base['bpb']; ps,sp=mix['bpb']; summary.append(dict(seed=base['seed'],ss=ss,ps=ps,sp=sp,pp=pp,first_when_second_serial=ps-ss,first_when_second_parallel=pp-sp,second_when_first_serial=sp-ss,second_when_first_parallel=pp-ps,interaction=pp-ps-sp+ss,sp_minus_ps=sp-ps,paired_interval=mix['interval'],sp_wins=mix['wins']))
    (out/'factorial.json').write_text(json.dumps(summary,indent=2)+'\n');print(summary,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser()
    for k in ('fit','panel','out'):p.add_argument(k,type=Path)
    run(**vars(p.parse_args()))
