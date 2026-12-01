"""Find independent recipe repeats from collector metadata; no submission files opened."""
from collections import defaultdict
import json
from pathlib import Path
import re
import sys

METRICS = ('train_wall_seconds', 'score_seconds', 'total_seconds', 'dev_bpb_tool_args')


def audit(rows):
    jobs = {}; repeats = defaultdict(list); mirrors = 0; conflicts = set()
    for d in rows:
        src = d['source']; key = (src.get('run'), src.get('job')); n = d['numbers']
        if None in key: continue
        manifest = tuple(sorted(d.get('files_sha256', {}).items()))
        regime = tuple(n.get(k) for k in ('mode','budget_seconds','stateless_check','test_time_adaptation'))
        valid = (all(n.get(k) is True for k in ('ok','roundtrip_check','offsets_check','causal_check'))
                 and n.get('stateless_check') is not False and not n.get('killed') and not n.get('over_budget')
                 and all(isinstance(n.get(k),(int,float)) for k in METRICS))
        signature = manifest, regime, valid, tuple(n.get(k) for k in METRICS)
        if key in jobs:
            mirrors += 1
            if jobs[key][0] != signature: conflicts.add(key)
        else: jobs[key] = (signature,d)
    eligible = 0
    for key, ((manifest,regime,valid,_),d) in jobs.items():
        if not (valid and key not in conflicts and manifest and all(re.fullmatch('[0-9a-f]{64}',v) for _,v in manifest)):
            continue
        eligible += 1; repeats[manifest,regime].append(d)
    groups = []
    for (_,regime), ds in repeats.items():
        if len(ds)<2: continue
        groups.append(dict(ids=[d['n'] for d in ds], regime=regime,
                  archive_digests=[d['source'].get('digest') for d in ds],
                  spread={k:max(d['numbers'][k] for d in ds)-min(d['numbers'][k] for d in ds) for k in METRICS}))
    return dict(rows=len(rows),distinct_jobs=len(jobs),extra_same_job_rows=mirrors,conflicting_jobs=len(conflicts),eligible=eligible,repeated_groups=groups)


if __name__=='__main__':
    paths=sorted(Path(sys.argv[1]).glob('[0-9]*.json'),key=lambda p:int(p.stem))
    print(json.dumps(audit([json.loads(p.read_bytes()) for p in paths]),indent=2))
