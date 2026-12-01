"""Unpackaged diagnostic: estimate attainable compression using recurrent tool-output lines."""
import collections,gzip,itertools,json,re
from pathlib import Path
header=re.compile(r'<\|start_header_id\|>tool<\|end_header_id\|>\n<tool_response>(.*?)</tool_response><\|eot_id\|>',re.S)
def candidates(text):
 for m in header.finditer(text):
  # Keep full lines; a partial line cannot be silently joined onto another line.
  for line in m.group(1).splitlines(keepends=True):
   if not line.endswith('\n') or not 32<=len(line)<=512 or '<|' in line or '<tool_' in line or '</tool_' in line:continue
   yield line

def read(n,f):return (json.loads(line) for line in itertools.islice(f,n))
with gzip.open('/data/train/sessions.jsonl.gz','rt') as f:
 counts=collections.Counter(); repos={};names=set()
 for doc in read(512,f):
  names.add(doc['repo_key']);unique=set()
  for line in candidates(doc['text']): counts[line]+=1;unique.add(line)
  for line in unique:
   if line not in repos:repos[line]=doc['repo_key']
   elif repos[line]!=doc['repo_key']:repos[line]=None
 # Require observed in at least two repos; rank by approximate byte savings, not test frequency.
 rank=sorted((s for s,c in counts.items() if c>=3 and repos[s] is None),key=lambda s:(-len(s.encode())*counts[s],s));K=(32,128,512,2048); ranks={line:i for i,line in enumerate(rank[:max(K)])};rows=collections.defaultdict(lambda:[0,0,0]+[0]*len(K)); observed=collections.Counter()
 for doc in read(256,f):
  s=doc['text'];d=rows['seen_repo' if doc['repo_key'] in names else 'unseen_repo']; d[0]+=1;d[1]+=len(s.encode());d[2]+=sum(len(m.group(1).encode()) for m in header.finditer(s));
  for line in candidates(s):
   i=ranks.get(line,999999);observed[i]+=1
   for j,k in enumerate(K):
    if i<k:d[3+j]+=len(line.encode())
 print('candidate dictionary count',len(rank),'K',K); print('sessions, all_bytes, tool_bytes, covered_bytes by K:',dict(rows));print('observed distinct among largest dictionary',len(set(observed)-{999999}))
