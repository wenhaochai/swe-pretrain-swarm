"""CPU-only deployment-width initialization check and miniature checkpoint replay."""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

import torch


def net(path):
    spec=importlib.util.spec_from_file_location(path.parent.parent.name,path)
    m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
    torch.manual_seed(52)
    return m.Net(dict(dim=512,heads=8,inter=1536,layers=8,vocab=256,context=64))


def main():
    p=argparse.ArgumentParser()
    for field in ('checkpoint','held','output'):p.add_argument(field,type=Path)
    a=p.parse_args();here=Path(__file__).resolve().parent;code=here/'recipe';base=here.parent/'qwen15-parallel/recipe'
    for f in ('train.py','codec.py','data.py'): assert (code/f).read_bytes()==(base/f).read_bytes()
    torch.set_num_threads(1);sys.path[:0]=[str(code),'/task'];from nanotb import score
    plain,late=net(base/'model.py'),net(code/'model.py'); weights=dict(late.named_parameters())
    common=dict(plain.named_parameters()); extra=set(weights)-set(common)
    assert extra=={f'blocks.{i}.head_gate' for i in range(1,8)}
    assert all(torch.equal(common[k],weights[k]) for k in common)
    rows=torch.randint(256,(2,64)); picks=torch.tensor([[2,20,41],[5,21,36]])
    with torch.no_grad(): assert torch.equal(plain.head(plain.hidden(rows)),late.head(late.hidden(rows)))
    loss=late(rows,picks);loss.backward()
    grads=[weights[k].grad.norm().item() for k in sorted(extra)];assert all(0<g<float('inf') for g in grads)
    del plain,late,weights,common,loss
    r=score.worker(str(code),str(a.checkpoint),str(a.held),0,1,None,device=torch.device('cpu'),stateless=True)
    assert r['bytes_args']>0 and not r['roundtrip_failures'] and not r['offset_failures']
    assert r['stateless']['ok'] and not r['stateless'].get('skipped',False) and r['stateless']['max_diff']==0
    assert r['causal']['ok'] and r['causal']['checks'] and r['causal']['max_diff']==0
    summary=dict(shared_weights_identical=True,initial_logits_identical=True,width=512,test_vocab=256,extra_parameters=7*512,gate_gradient_norms=grads,checkpoint_config=json.loads((a.checkpoint/'config.json').read_text()),held_train_argument_bytes=r['bytes_args'],causal_checks=len(r['causal']['checks']),causal_max_diff=r['causal']['max_diff'],stateless_max_diff=r['stateless']['max_diff'],roundtrip=True,offsets=True)
    with a.output.open('x') as f:json.dump(summary,f,indent=2);f.write('\n')
    print(summary)


if __name__=='__main__':main()
