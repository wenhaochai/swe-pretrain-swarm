"""Supplement an audited score with optional rank-zero feeder telemetry (never estimated)."""
import argparse,json,re,runpy
from pathlib import Path

base=Path(__file__).resolve().parent.parent/'data-v2-score-audit';audit=runpy.run_path(str(base/'audit.py'))
marker=re.compile(r'^\[extra [^\]\n]+\] final stats:')
line=re.compile(r'\[extra [^\]\n]+\] final stats: read=([0-9]{1,18}) kept=([0-9]{1,18}) prod=([0-9]{1,18}) pop=([0-9]{1,18}) miss=([0-9]{1,18})')

def feeder(tail):
    unknown=lambda why:dict(state=why,counters=None,pop_fraction_of_attempts=None)
    if not isinstance(tail,str):return unknown('no_train_log_tail')
    candidates=[s for s in tail.splitlines() if marker.match(s)]
    if not candidates:return unknown('not_observed')
    if len(candidates)!=1:return unknown('ambiguous')
    m=line.fullmatch(candidates[0]);
    if not m:return unknown('malformed')
    # A tail ending inside the final decimal field is not distinguishable from a complete line.
    if not re.search('(?:^|\n)'+re.escape(candidates[0])+r'\r?\n',tail):return unknown('unterminated')
    read,kept,prod,pop,miss=map(int,m.groups())
    if kept>read or pop>prod:return unknown('inconsistent')
    return dict(state='observed',counters=dict(read=read,kept=kept,prod=prod,pop=pop,miss=miss),pop_fraction_of_attempts=pop/(pop+miss) if pop+miss else None)

def report(arm,receipt,status,rows):
    score=audit['validate'](arm,receipt,status,rows)
    return dict(score=score,rank_zero_feeder=feeder(status['returned'].get('train_log_tail')))

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('arm',choices=audit['ARMS']);p.add_argument('index',type=Path);p.add_argument('receipt',type=Path);p.add_argument('status',type=Path);a=p.parse_args();print(json.dumps(report(a.arm,json.loads(a.receipt.read_bytes()),json.loads(a.status.read_bytes()),[json.loads(l) for l in a.index.read_bytes().splitlines()]),indent=2))
