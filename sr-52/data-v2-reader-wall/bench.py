"""Time both readers with matched record identity, encoding work and timing boundaries."""
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'data-v2-mailbox-lag'))
import check_lag as l


def independent(info,sub,tok,ref):
    def consume(i):
        out=[];tokens=0
        with l.closing(l.stream(info,i)._iter_subset_docs(sub)) as it:
            for text in l.islice(it,l.N):
                data=text.encode();tokens+=len(tok.encode_to_numpy(text));out.append(l.sha256(data).digest())
        assert out==ref[0][i];return tokens
    with l.ThreadPoolExecutor(8) as pool:tokens=sum(pool.map(consume,range(8)))
    return dict(tokens=tokens)


if __name__=='__main__':
    import numpy as np
    import train as tr
    toks,off=tr.load_source_tokens('/data/train');fit=np.random.default_rng(5241).choice(len(off),64,replace=False);tok=tr.fit_copy_tokenizer(toks,off[fit],tr.SourceDecoder('/data/tokenizer/tokenizer.json'),8192,64,52,max_mb=4.)
    info=l.es.auto_discover_subsets('/data/train');subs=sorted(info['weights'],key=lambda x:(-x[1],x[0]))[:2];assert len(subs)==2
    for panel,(sub,_) in enumerate(subs):
        ref=l.compare(info,sub,False);ratios=[]
        for pair in range(4):
            results={}
            for arm in (('stock','shared') if (pair+panel)%2==0 else ('shared','stock')):
                start=perf_counter();r=(independent if arm=='stock' else l.trial)(info,sub,tok,ref);r['elapsed']=perf_counter()-start;results[arm]=r
            a,b=results['stock'],results['shared'];assert a['tokens']==b['tokens'];ratios.append(b['elapsed']/a['elapsed']);print(l.json.dumps(dict(panel=panel,pair=pair,order=list(results),stock_s=a['elapsed'],shared_s=b['elapsed'],tokens=a['tokens'],direct=b['direct'],ratio=ratios[-1])),flush=True)
        print(l.json.dumps(dict(panel=panel,median_ratio=median(ratios),wins=sum(x<1 for x in ratios),passed=median(ratios)<=.9 and sum(x<1 for x in ratios)>=3)),flush=True)
