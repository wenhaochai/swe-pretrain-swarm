"""Check this CPU trainer's returned evidence against the *requested* policy and ranks.
Run with python -I audit_sharded.py LOG WORLD_SIZE dense|boundary. Do not infer GPU speed.
"""
import json
import math
from pathlib import Path
import re
from statistics import median
import sys


def audit(log,ranks,policy):
    if policy not in ('dense','boundary') or ranks<1: raise ValueError('invalid request')
    def rows(tag): return [json.loads(m) for m in re.findall(re.escape('['+tag+'] ')+r'(\{[^{}\n]*\})',log)]
    blocks=rows('remat_replay'); summaries=rows('replay_summary'); checks=rows('boundary-ok')
    if [b['block'] for b in blocks]!=list(range(4)) or [b['budget'] for b in blocks]!=[1.,.75,.75,1.]: raise ValueError('incomplete ABBA')
    for b in blocks:
        if not (b['world_size']==b['state_match_ranks']==ranks and b['state_match_all_ranks'] and b['checkpoint'] and b['split_checkpoint'] and b['tiles']==16): raise ValueError('rank state or replay policy')
        if len(b['losses'])!=11 or len(b['ms'])!=11 or not all(math.isfinite(v) and v>0 for v in b['ms']): raise ValueError('timing trajectory')
        if b['arg_bytes']<=0 or not all(math.isfinite(v) and v>=0 for v in [*b['losses'],b['train_arg_bpb']]): raise ValueError('invalid loss measurement')
        if any(b[k]!=blocks[0][k] for k in ('losses','arg_bytes','train_arg_bpb','rank0_state_digest')): raise ValueError('different trajectories')
    if sorted(q['rank'] for q in checks)!=list(range(ranks)) or not all((q['policy'],q['stock_steps'],q['candidate_steps'],q['post_skips'])==(policy,22,24,0 if policy=='dense' else 96) for q in checks): raise ValueError('incorrect treatment or incomplete rank coverage')
    ms=[median(b['ms'][3:]) for b in blocks]; ratios=[ms[0]/ms[1],ms[3]/ms[2]]
    if not summaries or not all(s==summaries[0] and s['steady_ms']==ms and s['ratios_by_order']==ratios and s['parity_ok'] and s['state_match_all_ranks'] and s['max_loss_gap']==s['max_train_arg_bpb_gap']==0 for s in summaries): raise ValueError('summary mismatch')
    if '[done] Inkling2Mini steps=2 ' not in log or 'PASS private reload: Unicode roundtrip/offsets, equal prefix after suffix edit, repeat after intervening call' not in log or '[exited with code 0]' not in log: raise ValueError('missing fresh fit, private reload or process success')
    return dict(blocks=blocks,summary=summaries[0],checks=sorted(checks,key=lambda q:q['rank']),fresh_steps=2,private_reload=True)


if __name__=='__main__':
    print(json.dumps(audit(Path(sys.argv[1]).read_text(),int(sys.argv[2]),sys.argv[3]),indent=2))
