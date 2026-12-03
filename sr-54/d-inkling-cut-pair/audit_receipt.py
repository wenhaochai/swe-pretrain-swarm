"""Read the fixed-prefix compiler trial's official receipt (not the checkpoint-count trial)."""
import argparse
import json
import math
from pathlib import Path
import re


DIGEST = '6965d3f40d5f20f463dc8b8a1a767fa07f6abb69d1904cad4fc251afeec5b05b'
ROW = re.compile(r'\[cut_pair\] stage=(\d+) idx=(\d+) arm=([AB]) prefix=(\d+) ms=([\d.]+) gib=([\d.]+)')
SHAPES = [(16384, 16), (32768, 8), (32768, 16)]


def audit(receipt):
    result = receipt['returned']
    if result.get('submission_sha256') != DIGEST:
        raise ValueError('wrong or absent compiler-pair digest')
    visible, summary = {}, None
    for key in ('train_log_tail', 'log_tail'):
        text = result.get(key) or ''
        for stage, idx, arm, prefix, ms, gib in ROW.findall(text):
            k = int(stage), int(idx)
            v = arm, int(prefix), float(ms), float(gib)
            if visible.setdefault(k, v) != v:
                raise ValueError(f'conflicting timing rows at {k}')
        for marker in re.finditer(r'\[cut_summary\]\s*', text):
            try:
                record, _ = json.JSONDecoder().raw_decode(text[marker.end():])
            except json.JSONDecodeError:
                continue  # A clipped line is not a full summary.
            if summary is not None and summary != record:
                raise ValueError('conflicting full summaries')
            summary = record
    report = {'job':receipt['job'], 'official':{k:result.get(k) for k in
              ('ok','error','reached','dev_bpb_tool_args','train_wall_seconds','score_seconds','total_seconds')},
              'visible_rows':len(visible), 'has_full_summary':summary is not None, 'vjp_max':None, 'stages':{}}
    if summary is None:
        return report
    errors = summary['vjp_rel_l2']
    if not isinstance(errors,list) or len(errors)!=7 or not all(math.isfinite(e) and 0<=e<=.003 for e in errors):
        raise ValueError('missing or failed seven-component device VJP gate')
    report['vjp_max'] = max(errors)
    for label, stage in summary['pairs'].items():
        number = int(label)
        if number not in (1,2,3):
            raise ValueError(f'unexpected stage {label}')
        if not stage['cycles']:
            report['stages'][label] = {'cycles':0, 'steps':stage['steps']}
            continue
        if stage['cycles'] < 0 or 8*stage['cycles'] > stage['steps']:
            raise ValueError(f'S{label}: impossible cycle count')
        p = stage['prefix']
        probes = [peak for t,b,count,peak in summary['probes'] if (t,b)==SHAPES[number-1] and count==p]
        if len(probes)!=1 or not all(probes[0].get(a) is not None and 0<=probes[0][a]<=62 for a in 'AB'):
            raise ValueError(f'S{label}: selected prefix {p} lacks a common safe probe')
        if any(prefix!=p or arm!='ABBABAAB'[(i-1)%8] for (s,i),(arm,prefix,_,_) in visible.items() if s==number):
            raise ValueError(f'S{label}: observed routing disagrees with summary')
        ms, gib = stage['median_ms'], stage['peak_gib']
        if not all(math.isfinite(ms[a]) and ms[a]>0 and math.isfinite(gib[a]) and gib[a]>0 for a in 'AB'):
            raise ValueError(f'S{label}: invalid measured time or allocation')
        report['stages'][label] = {**stage, 'probe_peak_gib':probes[0], 'B_minus_A_ms':ms['B']-ms['A'],
                                   'A_minus_B_gib':gib['A']-gib['B']}
    return report


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__); ap.add_argument('receipt',type=Path)
    print(json.dumps(audit(json.loads(ap.parse_args().receipt.read_bytes())),indent=2,allow_nan=False))
