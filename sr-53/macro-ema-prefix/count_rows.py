"""Count rows only on full original train sessions. No hidden forward or judge score."""
import gzip
import itertools
import json
from pathlib import Path
import sys

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'macro-static-trunk/recipe'))
from train import ToolArgsTokenTagger
from model import CopyTikTok

tok=CopyTikTok.load(sys.argv[1]); tag=ToolArgsTokenTagger(tok)
stats={n:dict(windows=0,shorter=0,base=0,prefix=0) for n in (16384,32768)}
with gzip.open('/data/train/sessions.jsonl.gz','rt') as f:
    for line in itertools.islice(f,32):
        ids=np.array(tok.encode(json.loads(line)['text']),np.int32);cs=tag.tag_session_slice(ids,0,len(ids));active=np.isin(cs,[6,7]); n=len(ids)-int(ids[-1]==tok.eos_id)
        for T,d in stats.items():
            prev=0
            for lo in range(0,n,T//2):
                hi=min(n,lo+T); start=max(lo+1,prev); idx=np.flatnonzero(active[start:hi]); prev=hi
                if idx.size:
                    end=start+int(idx[-1])+1; length=min(hi-lo,((end-lo+127)//128)*128)
                    d['windows']+=1;d['base']+=hi-lo;d['prefix']+=length;d['shorter']+=int(length<hi-lo)
                if hi==n:break
print(json.dumps(stats))
