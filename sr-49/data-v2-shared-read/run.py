"""Shared TRAIN reader proof of concept. Keep all text in memory only."""
from collections import Counter
from itertools import islice
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'data-ref-v2-15m/recipe'));import extra_stream as es
WORLD=8;DOCS=8

def routed(s,sub,limits=None):
    if limits is None:limits=[DOCS]*WORLD
    assert len(limits)==WORLD and max(limits)>0 and min(limits)>=0
    counts=[0]*WORLD;stride=s.lang_sorted_stride if sub in s._lang_sorted_subs else 1;phase=0
    while True:
        for i,raw in enumerate(es._open_gz_lines(s._subset_paths[sub])):
            chunk,rank=divmod(i,WORLD)
            if chunk%stride!=phase or counts[rank]==limits[rank]:continue
            s.docs_read+=1
            if not es._fast_accept_raw_line(raw,s.require_res1,s.require_think,s.require_tool_call):continue
            try:obj=json.loads(raw)
            except ValueError:continue
            if s.require_res1 and obj.get('resolved') not in (1,True):continue
            assert not s.exclude_repos
            txt=obj.get('text')
            if not txt or len(txt)<256:continue
            if sub in s._strip_stub_subs:txt=es._strip_trailing_empty_args_turn(txt)
            if (s.require_think and '<think>' not in txt) or (s.require_tool_call and '<tool_call>' not in txt):continue
            counts[rank]+=1;s.docs_kept+=1;yield rank,txt
            if counts==limits:return
        phase=(phase+1)%stride

def shared(s,sub):
    out=[[] for _ in range(WORLD)]
    for rank,txt in routed(s,sub):out[rank].append(txt)
    return out

def trial(info,mode):
    op=es._open_gz_lines;cnt=Counter();out=[]
    def counted(path):
        cnt['opens']+=1
        for raw in op(path):cnt['lines']+=1;cnt['bytes']+=len(raw);yield raw
    def stream(rank):return es.ExtraWindowStream('/data/train',SimpleNamespace(bos_id=0,eos_id=1),None,rank=rank,world=WORLD,discovered_info=info)
    with patch.object(es,'_open_gz_lines',counted):
        start=perf_counter()
        for sub,_ in info['weights']:
            if mode=='shared':
                s=stream(0);out.append(shared(s,sub));cnt.update(read=s.docs_read,kept=s.docs_kept)
            else:
                groups=[]
                for rank in range(WORLD):
                    s=stream(rank);groups.append(list(islice(s._iter_subset_docs(sub),DOCS)));cnt.update(read=s.docs_read,kept=s.docs_kept)
                out.append(groups)
        elapsed=perf_counter()-start
    assert cnt['kept']==len(out)*WORLD*DOCS;return out,dict(mode=mode,elapsed=elapsed,**cnt)

def main():
    info=es.auto_discover_subsets('/data/train');rows=[];ref=None
    for mode in ('stock','shared','shared','stock'):
        out,row=trial(info,mode);rows.append(row)
        if ref is None:ref=out
        else:assert out==ref and row['read']==rows[0]['read']
        del out
    pairs=[dict(seconds_ratio=b['elapsed']/a['elapsed'],byte_ratio=b['bytes']/a['bytes']) for a,b in [(rows[0],rows[1]),(rows[3],rows[2])]]
    print(json.dumps(dict(rows=rows,pairs=pairs,rank_subset_cells=len(ref)*WORLD,gate=all(max(p.values())<1 for p in pairs),scope='Fixed equal per-rank/subset prefixes, no cross-process delivery; independent reference readers run serially. Not trainer wall time, GPU speedup or official BPB.'),indent=2))

if __name__=='__main__':main()
