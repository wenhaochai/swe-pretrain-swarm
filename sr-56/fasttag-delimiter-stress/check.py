"""Compare the frozen tagger with its bundled byte reference on constructed inputs."""
import hashlib
from itertools import product
import json
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import numpy as np

root = Path(sys.argv[1]).resolve()
for name, sha in [('train','3e79a1036fb01190cebedc9b10a7a74fd798e449db2aaf63e9c71e7bfeac15e8'), ('model','b65db467d555b39b5fd41880cc003651f614ee5ef19912fdba1a412d585f17eb'), ('atomic_tagger','d474c9a423792c007593fde80a4a6796e6296a5a5d8f2acba7c178aafa2eb432')]:
    assert hashlib.sha256((root/(name+'.py')).read_bytes()).hexdigest() == sha
sys.path.insert(0,str(root))
import train

# Actual codec implementation with one-byte ranks, two optional atomic tags and an
# unassigned ID for exercising zero-byte pieces; this is not a fitted tokenizer.
sh, eh, eot = '<|start_header_id|>', '<|end_header_id|>', '<|eot_id|>'
op, cl = '<think>', '</think>'
tool = '<tool_call>{"name":"x","arguments":{"v":"abc"}}</tool_call>'
rows = []
for have_atoms in [False,True]:
    special = {s:256+i for i,s in enumerate([sh,eh,eot]+([op,cl] if have_atoms else []))}
    tok = train.M.CopyTikTok(r'(?s).', {bytes([i]):i for i in range(256)}, special, 272, 269,270)
    ref, fast = train._ReferenceTagger(tok), train.ToolArgsTokenTagger(tok)
    cases = []; fast_count = 0; cropped = 0; coverage = set()
    for lf,open_atomic,mid,close_mode,tail,ending in product(['','\n','\n\n'], [0,1], ['abc','ö','<abc','empty-id'], ['split','atomic','missing','incomplete'], ['',tool,'\n'+tool], ['eot','truncated','user']):
        body = tok.encode(lf)+(tok.encode(op) if open_atomic else list(op.encode()))
        body += [271] if mid=='empty-id' else tok.encode(mid)
        body += {'split':list(cl.encode()),'atomic':tok.encode(cl),'missing':[],'incomplete':list(b'</thi')}[close_mode] + tok.encode(tail)
        raw = np.asarray(tok.encode(sh+'assistant'+eh)+body+tok.encode({'eot':eot,'truncated':'','user':eot+sh+'user'+eh+'abc'+eot}[ending]),dtype=np.uint16)
        fast_count += bool(fast.think_prefix(np.asarray(body,dtype=np.uint16)))
        n=len(raw); cases.append(raw)
        for lo,hi in [(0,n),(0,n+1),(0,n//2),(n//3,n-1),(n,n)]:
            a,b=[tag.tag_session_slice(raw,lo,hi) for tag in (ref,fast)]
            assert a.dtype==b.dtype==np.uint8 and np.array_equal(a,b),(lf,open_atomic,mid,close_mode,tail,ending,lo,hi)
            coverage.update(a.tolist()); cropped+=1
    pairs=[]
    for i in range(6):
        pair=[None,None]
        for k in (i%2,1-i%2):
            tag=(ref,fast)[k]; start=perf_counter()
            for raw in cases: tag.tag_session_slice(raw,0,len(raw))
            pair[k]=perf_counter()-start
        if i>=2:pairs.append(pair)
    rows.append(dict(atomic_available=have_atoms,cases=len(cases),slice_checks=cropped,fast_prefix=fast_count,reference_prefix=len(cases)-fast_count,observed_labels=sorted(coverage),pairs=pairs,median_paired_ratio=median(a/b for a,b in pairs)))
print(json.dumps(rows,indent=2))
