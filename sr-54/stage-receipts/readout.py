"""Offline diagnostic for a single-seed trainer receipt. Never authorizes dispatch."""
import ast
import json
from pathlib import Path
import re
import sys


def single(text, pattern):
    matches = list(re.finditer(pattern, text, re.M))
    if len(matches) != 1:
        raise ValueError('missing or ambiguous log record')
    return matches[0]


def readout(receipt):
    ret = receipt['returned']; seed = ret['seeds']['0']
    marker = r'^=== seed0/train\.log \(tail\) ===$'
    start = single(ret['log_tail'],marker).end()
    text = re.split(r'^=== ',ret['log_tail'][start:],maxsplit=1,flags=re.M)[0]
    done = single(text,r'^\[done\] steps=(\d+) toks=(\d+\.\d{3})B [^\n]*? stages=(\[.{1,16384}?\]) ema=')
    stages = ast.literal_eval(done[3]); steps = 0; slots = 0; out = []
    if not isinstance(stages,list) or not stages: raise ValueError('empty or malformed stages')
    for j,s in enumerate(stages,1):
        n,b,t = (s[k] for k in ('steps','B','T'))
        if s['stage'] != j or not all(type(i) is int and i>0 for i in (n,b,t)):
            raise ValueError('invalid stage geometry')
        steps += n; slots += n*b*t
        out.append(dict(stage=j,steps=n,B=b,T=t,nominal_slots=n*b*t))
    if steps != int(done[1]) or steps != seed['steps'] or f'{slots/1e9:.3f}' != done[2]:
        raise ValueError('stage totals disagree with summary or structured steps')
    swap = re.findall(r'^\[meta_hotswap\] meta_s=([0-9.]+)s err=None ', text,re.M)
    return dict(job=receipt['job'],seed=0,stages=out,nominal_slots=slots,steps=steps,
                successful_metadata_swaps_observed=len(swap),scanner_elapsed_s_at_swaps=list(map(float,swap)))


if __name__=='__main__': print(json.dumps(readout(json.loads(Path(sys.argv[1]).read_bytes())),indent=2))
