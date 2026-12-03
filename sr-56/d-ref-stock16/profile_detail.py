"""Recover the existing rank-zero stage-step-25 event snapshots, never fill missing samples."""
from decimal import Decimal
import json
from pathlib import Path
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from compare import arm,compare,require

prefix='[prof_cuda_events '
keys=('fwd_trunk','ce_mtp','bwd','opt','total')
pattern=re.compile(r'\[prof_cuda_events m0 stage=S(\d+) T=(\d+) B=(\d+)\] '+
                   ' '.join(k+r'=(\d+\.\d{2})ms' for k in keys))


def snapshots(text,f):
    expected=[s for s in f['stages'][0] if s['steps']>=25];lines=[s[s.index(prefix):].strip() for s in text.splitlines() if prefix in s]
    require(len(lines)==len(expected),'missing or extra stage-step-25 snapshot')
    result={}
    for line,row in zip(lines,expected,strict=True):
        m=pattern.fullmatch(line);require(m is not None,'malformed CUDA-event line');stage,t,b=map(int,m.groups()[:3]);require((stage,t,b)==(row['stage'],row['T'],row['B']),'misordered stage or unexpected shape')
        vals=dict(zip(keys,map(Decimal,m.groups()[3:]),strict=True));total=vals['total'];require(total>0,'nonpositive event total')
        # Independently rounded to hundredths; CUDA returns float milliseconds.
        require(abs(sum(vals[k] for k in keys[:-1])-total)<=Decimal('.025')+total*Decimal('0.000001'),'component sum inconsistent with total')
        result[stage]={k:float(v) for k,v in vals.items()}
    return result


def report(log16,auto16,log4,auto4):
    f16,f4=(arm(s,n,t) for s,n,t in ((log16,auto16,16),(log4,auto4,4)));means=compare(f16,f4);a,b=snapshots(log16,f16),snapshots(log4,f4)
    for row in means:
        stage=row['stage'];row['step25_stock_event_ms']=a.get(stage);row['step25_short_event_ms']=b.get(stage)
        row['step25_stock_minus_short_ms']=({k:a[stage][k]-b[stage][k] for k in keys} if stage in a and stage in b else None)
    return means


if __name__=='__main__':
    _,log16,auto16,log4,auto4=sys.argv
    print(json.dumps(report(Path(log16).read_text(),json.loads(Path(auto16).read_text()),Path(log4).read_text(),json.loads(Path(auto4).read_text())),indent=2))
