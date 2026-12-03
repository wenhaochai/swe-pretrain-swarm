"""Split accepted-document retrieval time. No text or document fingerprints saved."""
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace
from unittest.mock import patch

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'data-ref-v2-15m/recipe'));import extra_stream as es

def replay(info,w,ref,instrument):
    s=es.ExtraWindowStream('/data/train',SimpleNamespace(bos_id=0,eos_id=1),None,rank=0,world=8,discovered_info=info,target_T=32768,n_workers=2)
    schedules={}
    def capture(*,args,**kwargs):
        i,sched=args;schedules[i]=sched;return SimpleNamespace(start=lambda:None)
    with patch.object(es.threading,'Thread',capture):assert s.start()
    sched=schedules[w];iters={k:s._iter_subset_docs(k) for k in set(sched)};stage=Counter();cnt=Counter();op=es._open_gz_lines
    def lines(path):
        it=op(path)
        while True:
            start=perf_counter()
            try:raw=next(it)
            except StopIteration:return
            stage['lines']+=perf_counter()-start;cnt['scanned_lines']+=1;cnt['scanned_bytes']+=len(raw);yield raw
    def timed(name,fn):
        def run(raw,*args):
            start=perf_counter();value=fn(raw,*args);stage[name]+=perf_counter()-start;cnt[name+'_lines']+=1;cnt[name+'_bytes']+=len(raw);return value
        return run
    with ExitStack() as stack:
        if instrument:
            for name,fn in [('_open_gz_lines',lines),('_fast_accept_raw_line',timed('check',es._fast_accept_raw_line)),('json',SimpleNamespace(loads=timed('parse',json.loads)))]:stack.enter_context(patch.object(es,name,fn))
        start=perf_counter();texts=[next(iters[sched[(i+w)%len(sched)]]) for i in range(ref['docs_kept'])];total=perf_counter()-start
    assert (s.docs_read,s.docs_kept)==(ref['docs_read'],ref['docs_kept']);row=dict(worker=w,instrumented=instrument,total_s=total)
    if instrument:
        assert cnt['scanned_lines']>=cnt['check_lines']==s.docs_read and cnt['parse_lines']>=s.docs_kept
        stage['other']=total-sum(stage.values());assert min(stage.values())>=0;row.update(stage_s=dict(stage),counts=dict(cnt))
    return texts,row

def main():
    info=es.auto_discover_subsets('/data/train');old=json.loads((HERE.parent/'data-v2-stream-profile/results.json').read_text())['rows'];rows=[];first={};counts={}
    for w,inst in [(0,False),(1,True),(1,False),(0,True),(0,True),(1,False),(1,True),(0,False)]:
        texts,row=replay(info,w,next(r for r in old if r['worker']==w),inst)
        if w in first:assert texts==first[w]
        else:first[w]=texts
        if inst:
            if w in counts:assert row['counts']==counts[w]
            else:counts[w]=row['counts']
        rows.append(row)
    measured=[r for r in rows if r['instrumented']];sec=sum(r['total_s'] for r in measured);share={k:sum(r['stage_s'][k] for r in measured)/sec for k in measured[0]['stage_s']};n=sum((Counter(r) for r in counts.values()),Counter())
    print(json.dumps(dict(rows=rows,stage_share=share,distinct_prefix_counts=dict(n),fraction_lines_checked=n['check_lines']/n['scanned_lines'],fraction_bytes_checked=n['check_bytes']/n['scanned_bytes'],scope='Rank zero; accepted TRAIN document prefixes only. Raw line time includes opening, buffered IO, gzip and yielding lines, not a pure decompression timer. Byte counts are decompressed line lengths, not disk IO. No CUDA, no tokenizer or packer.'),indent=2))

if __name__=='__main__':main()
