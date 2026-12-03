"""Exact eligible-argument range counts; build in bounded chunks, retain bits and ranks only."""
import importlib.util
import json
from pathlib import Path
import time
import numpy as np

HERE=Path(__file__).resolve().parent;OLD=HERE.parent/'data-native-two-choice'
spec=importlib.util.spec_from_file_location('choice',OLD/'run.py');m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m);t=m.t


class Index:
    def __init__(self,ids,cats,eos):
        self.n=len(ids);blocks=(self.n+255)//256;self.bits=np.zeros(blocks*32,np.uint8);self.sums=np.zeros(blocks+1,np.int64)
        for lo in range(0,self.n,1<<18):
            hi=min(lo+(1<<18),self.n);f=((cats[lo:hi]==6)|(cats[lo:hi]==7))&(ids[lo:hi]!=eos);f[1:]&=ids[lo:hi-1]!=eos;f[0]&=lo>0 and ids[lo-1]!=eos
            v=np.packbits(f,bitorder='little');self.bits[lo//8:lo//8+len(v)]=v;k=(hi-lo+255)//256;self.sums[lo//256+1:lo//256+k+1]=np.add.reduceat(f,np.arange(0,len(f),256),dtype=np.int64)
        np.cumsum(self.sums,out=self.sums)

    def rank(self,i):
        block,rem=divmod(int(i),256);a=block*32;key=int.from_bytes(self.bits[a:a+(rem+7)//8].tobytes(),'little');return int(self.sums[block])+(key&((1<<rem)-1)).bit_count()

    def count(self,seg):
        _,lo,hi,sf=seg;return self.rank(hi)-self.rank(min(hi,lo+max(1,sf)))


def main():
    old=json.loads((OLD/'results.json').read_text());rows=[]
    for seed,ex in [(4917,None),(4921,4917)]:
        tok,ids,cats,offs,hs,_=m.p.prepare(seed,ex);start=time.perf_counter();index=Index(ids,cats,tok.eos_id);build=time.perf_counter()-start
        for T in (16384,32768):
            n=1+np.maximum(0,(offs[:,1]-offs[:,0]-T+T//2-1)//(T//2));alt=((hs&0x7fffffff).astype(np.int64)+n//2)%n;aa,bb=[t.build_eval_aligned_bins(offs,T,sess_hashes=h) for h in (hs,alt)];pairs=[];short=0
            for a,b in zip(aa,bb,strict=True):
                def dense(seg):
                    v,c,e=t.assemble_and_tag_bin_fast(ids,cats,seg,T,tok.bos_id,tok.eos_id);_,y,val=t.build_dense_targets(v[None,:],c[None,:],e[None,:],tok.eos_id);return int((val&np.isin(y,[6,7])).sum())
                if a==b:short+=dense(a);continue
                assert len(a)==len(b)==1;oracle=(dense(a),dense(b));pairs.append((a[0],b[0],oracle))
            times=[]
            for _ in range(7):
                start=time.perf_counter();counts=[(index.count(a),index.count(b)) for a,b,_ in pairs];times.append(time.perf_counter()-start)
            assert counts==[o for _,_,o in pairs];ref=next(r for r in old['rows'] if r['seed']==seed and r['T']==T);assert short+sum(max(v) for v in counts)==sum(ref['choice']) and short+sum(v[0] for v in counts)==sum(ref['ref'])
            rows.append(dict(seed=seed,T=T,tokens=len(ids),index_bytes=index.bits.nbytes+index.sums.nbytes,build_ms=1000*build,differing_pairs=len(pairs),pair_query_ms=1000*float(np.median(times)),exact=True))
    print(json.dumps(dict(rows=rows,scope='Array bytes excluding workspace/Python objects; query-only median of seven warm CPU repeats, excluding bin construction. Not a full-run timing or Dev BPB.'),indent=2))

if __name__=='__main__':main()
