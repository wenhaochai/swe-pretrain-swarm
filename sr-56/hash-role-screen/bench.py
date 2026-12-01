"""Use a compatible sr-30-derived trainer directory and a runtime-fit codec."""
import argparse,time,sys
from pathlib import Path
import numpy as np
from atomic_tagger import AtomicThinkMixin
p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('codec');p.add_argument('--docs',type=int,default=256);a=p.parse_args();sys.path.insert(0,str(Path(a.source).resolve()));import train
class Fast(AtomicThinkMixin,train.ToolArgsTokenTagger): pass
ct=train.M.CopyTikTok.load(a.codec);orig=train.ToolArgsTokenTagger(ct);fast=Fast(ct);src=train.SourceDecoder('/data/tokenizer/tokenizer.json');offs=np.load('/data/train/offsets.npy');t=np.memmap('/data/train/tokens.bin',np.uint32,'r'); samples=[]
for i in np.random.default_rng(9056).choice(len(offs),a.docs,replace=False):
    s,b,e=src.decode_body(t,*offs[i]);y=np.array(([ct.bos_id] if b else [])+ct.encode(s),np.int64);samples.append(y)
for text in ['\n<think>foo</think><think>again</think>','<think>x','\n<think><abc></think>yes','\n\n<think>x</think>', '\n<think>x</think>']:
    ids=np.array(ct.encode('<|start_header_id|>assistant<|end_header_id|>'+text+'<|eot_id|>'));assert np.array_equal(orig.tag_session_slice(ids,0,len(ids)+1),fast.tag_session_slice(ids,0,len(ids)+1))
from statistics import median
times=[[],[]]
for r in range(4):
    outputs={}
    for k in ((0,1) if r%2==0 else (1,0)):
        tag=(orig,fast)[k];start=time.perf_counter();outputs[k]=[tag.tag_session_slice(y,0,len(y)+1) for y in samples];times[k].append(time.perf_counter()-start)
    assert all(np.array_equal(x,y) for x,y in zip(outputs[0],outputs[1]))
print('docs',len(samples),'tokens',sum(map(len,samples)),'bitwise_equal',True,'seconds',times,'ratio',median(times[0])/median(times[1]),flush=True)
