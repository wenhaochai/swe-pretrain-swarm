"""Inspect public collector metadata, and separately decode identifiable rank-zero stats."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

HERE=Path(__file__).resolve().parent
REF=HERE.parent/'data-ref-v2-15m'
COUNTS=r'read=(\d+) kept=(\d+) prod=(\d+) pop=(\d+) miss=(\d+)'

def telemetry(text):
    # Require a complete final line, not a truncated number at EOF.
    rows=[]
    for line in text.splitlines(keepends=True):
        if not line.endswith('\n'):continue
        m=re.fullmatch(r'\[extra m0\] final stats: '+COUNTS,line.strip());kind='final'
        if not m:
            m=re.fullmatch(r'\[extra m0\] cooldown reached t=[0-9.]+ step=\d+ -> 100% /data/train \('+COUNTS+r'\)',line.strip());kind='cooldown'
        if m:
            read,kept,prod,pop,miss=map(int,m.groups());assert kept<=read and pop<=prod
            rows.append(dict(kind=kind,read=read,kept=kept,produced=prod,popped=pop,missed=miss,hit_fraction=pop/(pop+miss) if pop+miss else None))
    return rows

def git(*args,data=None):return subprocess.check_output(['git',*args],input=data)

def main(rev,status):
    manifest=json.loads((REF/'check.json').read_text());files=manifest['files'];py={k:v for k,v in files.items() if k.endswith('.py')};assert len(py)==13 and all(hashlib.sha256((REF/'recipe'/k).read_bytes()).hexdigest()==v for k,v in files.items())
    tip=git('rev-parse','--verify',rev+'^{commit}').decode().strip();blobs=git('ls-tree','-r',tip,'--','auto').decode().splitlines();oids=[l.split()[2] for l in blobs if l.split('\t')[1].endswith('.json')];buf=git('cat-file','--batch',data=('\n'.join(oids)+'\n').encode());pos=0;counts=Counter();hist=Counter();matches=[];legacy=None
    for oid in oids:
        end=buf.index(b'\n',pos);obj,typ,n=buf[pos:end].decode().split();assert obj==oid and typ=='blob';start=end+1;pos=start+int(n)+1;v=json.loads(buf[start:pos-1]);f=v.get('files_sha256') or {};src={k:h for k,h in f.items() if k.endswith('.py')};x=v['numbers'];counts['records']+=1
        if not src:counts['missing_python_hashes']+=1
        hist[sum(src.get(k)==h for k,h in py.items())]+=1
        exact=src==py;decl=x.get('budget_declared') is True and x.get('budget_seconds')==900;archive=v.get('source',{}).get('digest')=='sha256:'+manifest['sha256']
        for k,b in [('exact_python',exact),('exact_python_declared900',exact and decl),('exact_file_map',files==f),('exact_archive',archive),('numbers_with_extra_stats','extra_stats' in x),('numbers_with_train_log_tail','train_log_tail' in x)]:counts[k]+=int(b)
        if exact or archive:matches.append(dict(id=v['id'],agent=v['agent'],declared900=decl,exact_archive=archive,ok=x.get('ok'),ranked_bpb=x.get('dev_bpb_tool_args')))
        if v['id']=='nanotb/425':legacy=v
    assert pos==len(buf) and legacy is not None
    z=json.loads(Path(status).read_text());v=z['returned'];assert z['state']=='completed' and z['job']==0 and legacy['source']['digest']=='sha256:'+v['submission_sha256'] and v['dev_bpb_tool_args']==legacy['numbers']['dev_bpb_tool_args']
    tail=v['train_log_tail'];test='[extra m0] final stats: read=9 kept=7 prod=5 pop=3 miss=2';assert telemetry(test)==[] and telemetry(test+'\n')[0]['hit_fraction']==.6 and telemetry('[extra m0] cooldown reached t=0.761 step=123 -> 100% /data/train (read=9 kept=7 prod=5 pop=3 miss=2)\n')[0]['kind']=='cooldown'
    print(json.dumps(dict(snapshot=tip,counts=counts,matching_reference_hash_count=hist,matches=matches,legacy_transport_check=dict(id=legacy['id'],training_tail_chars=len(tail),rank0_extra_rows=telemetry(tail),steps=v['seeds']['0']['steps']),scope='Collector file maps/archive digests are metadata only. Missing hashes cannot prove mismatch. Legacy job checks response transport, not a v2 comparator. Empty/truncated log yields no counter estimate. Rank-zero counters never imply all-rank delivery or final queue depth.'),indent=2))

if __name__=='__main__':main(*sys.argv[1:])
