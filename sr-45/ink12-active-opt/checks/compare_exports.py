"""Compare matching trained exports, including synthetic logits on packed documents."""
import argparse
import json
from pathlib import Path
import sys

import torch


def compare(code, parent, candidate):
    sys.path.insert(0, str(code.resolve()))
    import model
    assert (parent/'custom_tok.json').read_bytes() == (candidate/'custom_tok.json').read_bytes()
    a,b = [json.loads((d/'config.json').read_text()) for d in (parent,candidate)]
    assert a['model'] == b['model']
    for key in ('steps','total_tokens','selection'):
        assert a['train_summary'][key] == b['train_summary'][key]
    cfg = a['model']; passes = cfg['loop_num_passes']
    states = [torch.load(d/'model.pt',weights_only=True,map_location='cpu') for d in (parent,candidate)]
    assert states[0].keys() == states[1].keys()
    diffs={'active':[], 'inactive':[]}
    for k,v in states[0].items():
        inactive = passes == 1 and ('_msg_gate.' in k or k=='message_queries')
        value = (v-states[1][k]).abs().max().item()
        diffs['inactive' if inactive else 'active'].append(value)
    gen=torch.Generator().manual_seed(948); ids=torch.randint(0,cfg['vocab'],(2,37),generator=gen)
    ids[:,17]=cfg['eos_id']; cu,mx=model.doc_boundaries(ids,cfg['eos_id']); logits=[]
    with torch.inference_mode():
        m=model.Inkling2Mini(cfg).eval()
        for state in states:
            m.load_state_dict(state,strict=True)
            logits.append(m.lm_head(m.hidden(ids.flatten(),cu,mx)))
    delta=(logits[0]-logits[1]).abs().max().item()
    return dict(passes=passes,steps=a['train_summary']['steps'],tokens=a['train_summary']['total_tokens'],
                logits_max_abs=delta,logit_count=logits[0].numel(),
                groups={k:{'n':len(v),'different':sum(x!=0 for x in v),'max_abs':max(v,default=0.)} for k,v in diffs.items()})


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    for name in ('code','parent','candidate'):p.add_argument(name,type=Path)
    a=p.parse_args();out=compare(a.code,a.parent,a.candidate);print(json.dumps(out),flush=True)
    assert out['logits_max_abs'] == 0 and out['groups']['active']['different'] == 0, 'Not bitwise on active path'
