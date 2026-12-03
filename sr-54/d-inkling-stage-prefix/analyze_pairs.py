"""Summarize complete, non-profiled stage-local checkpoint ABBA+BAAB pairs."""
import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
from statistics import mean, median

PAT = re.compile(r'\[paired\] stage=(\d+) idx=(\d+) arm=([AB]) prefix=(\d+) ms=([\d.]+) gib=([\d.]+)')

def summarize(text, profiled_step=20):
    rows = defaultdict(dict)
    for stage,idx,arm,prefix,ms,gib in PAT.findall(text):
        key, i = int(stage), int(idx)
        data = (arm, int(prefix), float(ms), float(gib))
        if i in rows[key] and rows[key][i] != data:
            raise ValueError(f'conflicting records for S{stage} step {i}')
        rows[key][i] = data
    out = {}
    for stg, obs in sorted(rows.items()):
        pairs = []
        for start in range(9, max(obs)-6, 8):
            if profiled_step in range(start,start+8) or not all(i in obs for i in range(start,start+8)):
                continue
            window = [obs[i] for i in range(start,start+8)]
            if ''.join(r[0] for r in window) != 'ABBABAAB':
                raise ValueError(f'unexpected order in S{stg} cycle {start}')
            prefixes = [set(r[1] for r in window if r[0]==a) for a in 'AB']
            if any(len(p)!=1 for p in prefixes): raise ValueError('policy changed during cycle')
            if prefixes[0] == prefixes[1]: continue
            avgs = [mean(r[2] for r in window if r[0]==a) for a in 'AB']
            ratios = [mean(r[2] for r in half if r[0]=='A') / mean(r[2] for r in half if r[0]=='B') for half in (window[:4],window[4:])]
            pairs.append((avgs, ratios, [max(r[3] for r in window if r[0]==a) for a in 'AB']))
        n = len(pairs)
        if not n:
            out[stg] = {'pairs':0,'observed_steps':len(obs),'note':'no distinct, complete unprofiled comparison'}; continue
        out[stg] = {'pairs':n,'observed_steps':len(obs), 'cycle_median_ms':{a:median(p[0][i] for p in pairs) for i,a in enumerate('AB')},
                    'median_cycle_A_over_B':median(p[0][0]/p[0][1] for p in pairs),
                    'median_A_over_B_by_order':{a:median(p[1][i] for p in pairs) for i,a in enumerate(('ABBA','BAAB'))},
                    'peak_allocated_gib':{a:max(p[2][i] for p in pairs) for i,a in enumerate('AB')}}
    return out

if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('trace',type=Path);a=ap.parse_args();print(json.dumps(summarize(a.trace.read_text()),indent=2))
