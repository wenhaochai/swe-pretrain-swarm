"""Compare whole padded-bucket clearing with clearing only padding and absent rows."""
import argparse
import ast
from pathlib import Path
import sys
from types import SimpleNamespace

import torch


def reference(source):
    text=(source/'optim_zero1.py').read_text();tree=ast.parse(text)
    cls=next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='ShardedInklingMuonH')
    step=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='step')
    loop,=[n for n in step.body if isinstance(n,ast.For) and ast.unparse(n.iter)=='self.groups.items()']
    ns={'torch':torch};exec('def pack(self):\n'+''.join('    '+l+'\n' for l in ast.unparse(loop).splitlines()),ns);return ns['pack']


def selective(self):
    for key,idx in self.groups.items():
        buf=self.g_tot_buf[key]
        if self.has_padding[key]:buf[len(idx):].zero_()
        dst,src=[],[]
        for pos,oi in enumerate(idx):
            g=self.muon_params[oi].grad
            if g is None:buf[pos].zero_()
            else:dst.append(buf[pos]);src.append(g.t() if self.is_transposed[oi] else g)
        if dst:torch._foreach_copy_(dst,src)


def main(source):
    pack=reference(source);key=(4,8);torch.manual_seed(53)
    for count in (1,7,8,9,16):
        total=(count+7)//8*8
        ps=[torch.nn.Parameter(torch.randn(*(key[::-1] if i%2 else key))) for i in range(count)]
        s=SimpleNamespace(groups={key:list(range(count))},has_padding={key:total!=count},is_transposed=[i%2 for i in range(count)],muon_params=ps)
        a,b=torch.empty(total,*key),torch.empty(total,*key)
        for step in range(6):
            for i,p in enumerate(ps):p.grad=None if (step==0 or (step!=1 and (i+step)%3==0)) else torch.randn_like(p)
            for buf,fn in ((a,pack),(b,selective)):
                buf.fill_(float('nan'));s.g_tot_buf={key:buf};fn(s)
            assert torch.equal(a,b) and torch.isfinite(b).all()
    sys.path.insert(0,str(source));import train as tr
    sys.argv=['train.py','--data','unused','--out','unused'];args=tr.parse();v=args.target_vocab
    with torch.device('meta'):
        m=tr.M.Inkling2Mini(tr._build_inkling_cfg(args,v,v-12,v-11,32768));opt=tr.OZ.ShardedInklingMuonH(m,rank=0,world=8)
        old=sum(opt.g_tot_buf[k].numel()*4 for k in opt.groups if opt.has_padding[k]);tail=sum((len(opt.padded_idx[k])-len(ids))*k[0]*k[1]*4 for k,ids in opt.groups.items())
    print(f'30 cases matched; staged padded buckets: whole={old} bytes, tails={tail} bytes, max avoided clearing={old-tail} bytes/update/rank')


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('source',type=Path);a=p.parse_args();main(a.source.resolve())
