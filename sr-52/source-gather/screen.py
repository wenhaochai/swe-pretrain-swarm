"""Source-only and downstream timing; all corpus and codec inputs are train-only."""
import argparse
import hashlib
from pathlib import Path
import sys
from time import perf_counter
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'attempt-novelty/recipe'))
from train import SourceDecoder, load_source_tokens
from model import CopyTikTok


class GatherDecoder(SourceDecoder):
    def __init__(self, tok_path):
        super().__init__(tok_path)
        self.table = np.asarray(self.pb, dtype=object)

    def decode_body(self, toks, slo, shi):
        hb = shi > slo and int(toks[slo]) == self.bos_id
        he = shi > slo+int(hb) and int(toks[shi-1]) == self.eos_id
        body = self.table[toks[slo+int(hb):shi-int(he)]].tolist()
        return b''.join(body).decode('utf-8', errors='replace'), hb, he


def run(root, codec, seed):
    tokens, offsets = load_source_tokens(root/'train'); path = root/'tokenizer/tokenizer.json'
    a,b = SourceDecoder(path), GatherDecoder(path); tok = CopyTikTok.load(str(codec))
    special = [a.bos_id,a.eos_id]; bad = a.pb.index(b'\xff')
    for row in [[],special,special[:1],special[1:],[bad],special+[bad], [a.bos_id,bad,a.eos_id]]:
        x=np.array(row,dtype=tokens.dtype); assert a.decode_body(x,0,len(x))==b.decode_body(x,0,len(x))
    ids=sorted(range(len(offsets)), key=lambda i:hashlib.blake2b(f'{seed}/{i}'.encode(),digest_size=16).digest())[:64]
    for i in ids:
        lo,hi=offsets[i];assert a.decode_body(tokens,lo,hi)==b.decode_body(tokens,lo,hi)
    print('seed',seed,'docs',len(ids),'source ids',sum(int(offsets[i,1]-offsets[i,0]) for i in ids),flush=True)
    for pack in (False,True):
        def trial(dec):
            t=perf_counter(); texts=[];flags=[]
            for i in ids:
                text,h,e=dec.decode_body(tokens,*offsets[i]);texts.append(text);flags.append((h,e))
            if pack:
                out=[]; lens=[]
                for x,(h,e) in zip(tok.encode_batch(texts,num_threads=2),flags):
                    n=len(x)+int(h)+int(e);arr=np.empty(n,dtype=np.uint16)
                    if h:arr[0]=tok.bos_id
                    arr[int(h):int(h)+len(x)]=x
                    if e:arr[-1]=tok.eos_id
                    out.append(arr);lens.append(n)
                payload=np.concatenate(out).tobytes(); dt=perf_counter()-t
                return dt,(hashlib.sha256(payload).digest(),lens)
            return perf_counter()-t,None
        _, ref=trial(a); _,probe=trial(b);assert probe==ref
        ratios=[]
        for order in [(a,b),(b,a)]*2:
            times={}
            for dec in order:
                times[dec],sig=trial(dec);assert sig==ref
            ratios.append(times[b]/times[a]); print('pack',pack,'A/B seconds',times[a],times[b],flush=True)
        print('pack',pack,'median paired B/A',np.median(ratios),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('codec',type=Path);p.add_argument('seed',type=int);run(**vars(p.parse_args()))
