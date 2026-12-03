"""Stage-local paired update statistics. Rows contain rank-max elapsed ms and allocated GiB."""
from collections import defaultdict
from math import isfinite
from statistics import mean, median

ORDER = 'ABBABAAB'


def summarize(rows):
    groups = defaultdict(dict)
    for stage,t,b,step,arm,ms,gib in rows:
        obs = groups[stage,t,b]
        if step < 1 or step in obs or arm != ORDER[(step-1) % 8]:
            raise ValueError('bad step number, duplicate, or unexpected arm')
        if not (isfinite(ms) and ms > 0 and isfinite(gib) and gib > 0):
            raise ValueError('invalid measurement')
        obs[step] = (arm,ms,gib)
    summaries = []
    for (stage,t,b), obs in sorted(groups.items()):
        cycles = []
        for start in range(9, max(obs)-6, 8):
            indices = range(start,start+8)
            if 25 not in indices and all(i in obs for i in indices):
                cycles.append([obs[i] for i in indices])
        summary = dict(stage=stage,T=t,B=b,tokens_per_update=t*b,rows=len(obs),eligible_cycles=len(cycles))
        if cycles:
            times = {a:[mean(ms for arm,ms,_ in c if arm==a) for c in cycles] for a in 'AB'}
            ratios = [a/bb for a,bb in zip(times['A'],times['B'])]
            summary.update(median_cycle_ms={a:median(v) for a,v in times.items()},
                           max_gib={a:max(g for c in cycles for arm,_,g in c if arm==a) for a in 'AB'},
                           median_A_over_B=median(ratios),B_faster_cycles=sum(r>1 for r in ratios))
        summaries.append(summary)
    return summaries
