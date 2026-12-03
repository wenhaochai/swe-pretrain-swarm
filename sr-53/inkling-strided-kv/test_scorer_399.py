"""Compare CPU logits from two /399 loaders on one fresh synthetic checkpoint."""
import argparse
import json
from pathlib import Path
import sys
import tempfile
import types

import torch
from tokenizers import Tokenizer, models
sys.path.insert(0,str(Path(__file__).resolve().parent))
from score_only_399 import render


def main(srcdir):
    torch.set_num_threads(1);torch.manual_seed(53)
    model=srcdir/'model.py';source=model.read_bytes()
    patched=render(source,(srcdir/'inkling_static_sconv.py').read_bytes())
    def module(name,code):
        m=types.ModuleType(name);m.__file__=str(model);exec(compile(code,str(model),'exec'),m.__dict__);return m
    ref,new=module('stock399',source),module('guard399',patched)
    c=dict(ref.CONFIG,hidden=64,inter=128,heads=4,kv_heads=1,head_dim=16,d_rel=4,
           vocab=128,bos_id=126,eos_id=127,seq_len=64,hydra_rows=128,hydra_head_dim=8)
    init=ref.Inkling2Mini(c);init.init_weights(53)
    with tempfile.TemporaryDirectory() as tmp:
        out=Path(tmp);torch.save(init.state_dict(),out/'model.pt');(out/'config.json').write_text(json.dumps(dict(model=c)))
        Tokenizer(models.WordLevel({str(i):i for i in range(c['vocab'])})).save(str(out/'tokenizer.json'))
        ids=torch.randint(0,126,(2,41));ids[:,[3,20]]=127
        suffix=ids.clone();suffix[:,28:]=(ids[:,28:]+7)%126
        seq=(ids,suffix,ids.flip(0).contiguous(),ids,ids[:1,:1])
        outputs=[]
        for m,guard in ((ref,False),(new,True)):
            scorer=m.load(tmp,'cpu').eval();seen=[];conv=m.static_sconv
            def record(x,*args):
                if x.shape[1]==2*c['kv_heads']*c['head_dim']:seen.append(x.stride(0))
                return conv(x,*args)
            m.static_sconv=record;arm=[]
            for x in seq:
                seen.clear();y=scorer.logits(x);assert torch.isfinite(y).all();arm.append(y)
                dense=2*c['kv_heads']*c['head_dim'];packed=c['heads']*(c['head_dim']+1+c['d_rel'])+dense
                # A one-row slice is already contiguous; contiguous() need not copy it.
                assert seen==[packed if guard or x.numel()==1 else dense]*15,seen
            assert torch.equal(arm[0],arm[3]) and torch.equal(arm[0][:,:28],arm[1][:,:28])
            assert not torch.equal(arm[0][:,28:],arm[1][:,28:])
            outputs.append(arm)
        assert all(torch.equal(a,b) for a,b in zip(*outputs,strict=True))
        print(json.dumps(dict(device='cpu',layers=c['layers'],sliding_visits=15,shapes=[list(x.shape) for x in seq],exact=True)))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('srcdir',type=Path);main(p.parse_args().srcdir.resolve())
