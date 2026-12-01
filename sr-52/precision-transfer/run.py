"""Test both residual orders under CPU BF16 using disposable copies of the trainers."""
import argparse
import json
from pathlib import Path
import subprocess
import sys
import tempfile


def replace(s,old,new):
    assert s.count(old)==1,old
    return s.replace(old,new)


def run(fit,panel,out,fp32):
    here=Path(__file__).resolve().parent; parent=here.parent/'qwen15-parallel'
    with tempfile.TemporaryDirectory(dir='/tmp',prefix='sr52-bf16-') as tmp:
        arms=[]
        for serial in (True,False):
            arm=Path(tmp)/('serial' if serial else 'parallel'); arm.mkdir(); arms.append(arm)
            for name in ('codec.py','data.py','train.py','model.py'):
                s=subprocess.check_output(['git','-C',str(here),'show',f'844d60e:sr-48/qwen15-control/{name}'],text=True) if serial else (parent/'recipe'/name).read_text()
                if name=='train.py':
                    s=replace(s,'32768 if tiny else 8_388_608','524288 if tiny else 8_388_608'); s=replace(s,'enabled=cuda): loss=model','enabled=True): loss=model')
                if name=='model.py':
                    s=replace(s,'if z.is_cuda: z=z.bfloat16()','assert self.embed.weight.dtype==torch.float32\n        z=z.bfloat16()');s=replace(s,'        return norm(z,self.n)','        assert z.dtype==torch.bfloat16\n        return norm(z,self.n)');s=replace(s,"enabled=self.device.type=='cuda'",'enabled=True');s=replace(s,'return self.net.head(self.net.hidden(ids.to(self.device)))','pred=self.net.head(self.net.hidden(ids.to(self.device)))\n            assert pred.dtype==torch.bfloat16\n            return pred');s=replace(s,'            loss=loss+w*F.cross_entropy','            assert pred.dtype==torch.bfloat16\n            loss=loss+w*F.cross_entropy')
                (arm/name).write_text(s)
        subprocess.run([sys.executable,'-IB',str(parent/'pair.py'),*arms,fit,panel,out],check=True)
    rows=json.loads((out/'results.json').read_text()); ref=json.loads((here.parent/'coverage-transfer/results.json').read_text())
    for r,f in zip(rows,ref):
        assert all(r[k]==f[k] for k in ('input_tokens','seed','bytes','draws','repos','steps'))
        for k in (0,1):
            a,b=[d/f"{r['seed']}-{k}" for d in (out,fp32)];assert (a/'tokenizer.json').read_bytes()==(b/'tokenizer.json').read_bytes(); sa,sb=[json.loads((p/'train_stats.json').read_text()) for p in (a,b)];assert all(sa[k]==sb[k] for k in ('steps','input_tokens','swa_steps','parameters'));r.setdefault('clock_s',[]).append(sa['clock_s'])
        r['fp32_effect']=f['delta'];r['bf16_minus_fp32_effect']=r['delta']-f['delta']; print(r,flush=True)
    (out/'precision.json').write_text(json.dumps(rows,indent=2)+'\n')

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    for k in ('fit','panel','out','fp32'): ap.add_argument(k,type=Path)
    run(**vars(ap.parse_args()))
