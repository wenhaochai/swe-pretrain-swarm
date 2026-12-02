"""Check exact judge offsets under arbitrary valid UTF-8 token splits and fallback cases."""
import itertools
import json
from pathlib import Path
import sys
from time import perf_counter
from types import SimpleNamespace

sys.path[:0] = [str(Path(__file__).resolve().parent / 'recipe'), '/task']
import numpy as np
from nanotb.appl import decode_offsets
from args_prior import piece_offsets
from model import CopyTikTok


def compare(parts):
    pb=list(dict.fromkeys(parts)); indices={b:i for i,b in enumerate(pb)}
    ids=[indices[b] for b in parts]; text=b''.join(parts).decode(errors='replace')
    tok=SimpleNamespace(pb=pb,decode=lambda ii:b''.join(pb[i] for i in ii).decode(errors='replace'))
    lens=[]
    for b in pb:
        try: s=b.decode(); lens.append(len(s) if s and not s.endswith('�') else -1)
        except UnicodeDecodeError: lens.append(-1)
    a=piece_offsets(tok,ids,text,np.array(lens),np.array(list(map(len,pb))))
    b=decode_offsets(SimpleNamespace(detokenize=tok.decode),ids,text)
    assert (a is None and b is None) or np.array_equal(a,b),parts


def run():
    n=0
    for s in ('aé甲x','🙂aé','�a','🙂�x','é🙂'):
        raw=s.encode()
        for cut in itertools.product((False,True),repeat=len(raw)-1):
            edges=[0]+[i+1 for i,v in enumerate(cut) if v]+[len(raw)]
            compare([raw[a:b] for a,b in zip(edges,edges[1:])]); n+=1
    for ps in ([b'',b'a'],[b'\xff',b'b'],[b'x',b'\xff'],[b'a',b'',b'b']): compare(ps); n+=1
    tok=CopyTikTok(r'(?s).',{bytes([i]):i for i in range(256)}, {'<eos>':256},257,256,256)
    text=('file:naïve/café_甲🙂.py\n'*2000); ids=tok.encode(text)
    char=np.array([len(s) if s and not s.endswith('�') else -1 for s in tok.ps]); byte=np.array(list(map(len,tok.pb)))
    times=[[],[]]; codec=SimpleNamespace(detokenize=tok.decode)
    for a,b in [(0,1),(1,0),(0,1)]:
        for i in (a,b):
            t=perf_counter()
            if i: test=piece_offsets(tok,ids,text,char,byte)
            else: ref=decode_offsets(codec,ids,text)
            times[i].append(perf_counter()-t)
        assert np.array_equal(test,ref)
    return dict(split_cases=n,exact=True,synthetic_tokens=len(ids),reference_seconds=times[0],candidate_seconds=times[1])


if __name__=='__main__': print(json.dumps(run(), indent=2))
