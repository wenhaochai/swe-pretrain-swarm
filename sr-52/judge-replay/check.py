"""Replay a pre-update TRAIN smoke score with the restored stateless judge."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import torch


def main():
    p=argparse.ArgumentParser()
    for key in ('recipe','smoke','held','output'):p.add_argument(key,type=Path)
    a=p.parse_args();torch.set_num_threads(1);sys.path.append('/task')
    from nanotb import score
    prev=json.loads((a.smoke/'score.json').read_text());ck=a.smoke/'ckpt'
    r=score.worker(str(a.recipe.resolve()),str(ck),str(a.held),0,1,None,device=torch.device('cpu'),stateless=True)
    keys='sessions tokens scored_tokens model_tokens bits bytes bits_all bytes_all bits_tool bytes_tool bits_args bytes_args'.split()
    assert all(prev[k]==r[k] for k in keys) and r['bytes_args']>0
    assert r['stateless']['ok'] and not r['stateless'].get('skipped',False) and r['stateless']['max_diff']==0
    assert r['causal']['ok'] and r['causal']['max_diff']==0 and r['causal']['checks']
    assert not r['offset_failures'] and not r['roundtrip_failures']
    summary=dict(equal_pre_update_fields=keys,train_tokens=r['tokens'],argument_bytes=r['bytes_args'],argument_bits=r['bits_args'],causal_checks=len(r['causal']['checks']),causal_max_diff=r['causal']['max_diff'],stateless=r['stateless'],roundtrip=True,offsets=True,scorer_sha256=hashlib.sha256(Path(score.__file__).read_bytes()).hexdigest())
    with a.output.open('x') as f:json.dump(summary,f,indent=2);f.write('\n')
    print(summary)


if __name__=='__main__':main()
