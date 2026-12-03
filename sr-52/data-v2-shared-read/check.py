"""Bound redundant source-line work; sequential emulation deliberately excludes IPC."""
from contextlib import closing
from hashlib import sha256
from itertools import islice
import json
from pathlib import Path
import sys
from time import perf_counter,process_time
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'data-v2-control15/recipe'))
import extra_stream as es


def compare(info,sub,shared):
    streams=[es.ExtraWindowStream('/data/train',SimpleNamespace(bos_id=0,eos_id=1),None,rank=i,world=8,discovered_info=info) for i in range(8)]
    output=[[] for _ in streams]; raw_bytes=lines=opens=0; original=es._open_gz_lines
    def counted(path):
        nonlocal raw_bytes,lines,opens
        opens+=1
        with closing(original(path)) as gen:
            for raw in gen:
                raw_bytes+=len(raw); lines+=1; yield raw
    t=perf_counter(); cpu=process_time()
    if not shared:
        with patch.object(es,'_open_gz_lines',counted):
            for i,s in enumerate(streams):
                with closing(s._iter_subset_docs(sub)) as it:
                    output[i]=[sha256(txt.encode()).digest() for txt in islice(it,8)]
        assert opens==8, 'stock needed a second pass'
    else:
        s=streams[0]; mod=8*(s.lang_sorted_stride if sub in s._lang_sorted_subs else 1)
        with closing(counted(info['paths'][sub])) as it:
            for j,raw in enumerate(it):
                i=j%mod
                if i>=8 or len(output[i])==8:continue
                if not es._fast_accept_raw_line(raw,s.require_res1,s.require_think,s.require_tool_call):continue
                try:obj=json.loads(raw)
                except (ValueError,UnicodeError):continue
                if s.require_res1 and obj.get('resolved') not in (1,True):continue
                txt=obj.get('text');
                if not txt or len(txt)<256:continue
                if sub in s._strip_stub_subs:txt=es._strip_trailing_empty_args_turn(txt)
                if s.require_think and '<think>' not in txt:continue
                if s.require_tool_call and '<tool_call>' not in txt:continue
                output[i].append(sha256(txt.encode()).digest())
                if all(len(v)==8 for v in output):break
    assert all(len(v)==8 for v in output)
    return output,dict(logical_line_bytes=raw_bytes,lines=lines,opens=opens,cpu_s=process_time()-cpu,wall_s=perf_counter()-t)


if __name__=='__main__':
    info=es.auto_discover_subsets('/data/train'); subs=sorted(info['weights'],key=lambda x:(-x[1],x[0]))[:2];assert len(subs)==2
    for j,(sub,w) in enumerate(subs):
        rows={}; seq={}
        for shared in ((False,True) if j==0 else (True,False)):
            seq[shared],rows[shared]=compare(info,sub,shared)
        assert seq[0]==seq[1];ratio=rows[1]['logical_line_bytes']/rows[0]['logical_line_bytes'];print(json.dumps(dict(panel=j,weight=w,stride=2 if sub in info['lang_sorted'] else 1,stock=rows[0],shared=rows[1],ratio=ratio,passed=ratio<=.35)),flush=True)
