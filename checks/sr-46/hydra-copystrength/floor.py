"""Hard lower bound on categorical copy-mixture argument BPB for any neural predictor."""
from pathlib import Path
import hashlib,json,math
p=Path('/workspace/hydra-copyspan46/results.json');assert hashlib.sha256(p.read_bytes()).hexdigest()=='1fa40fea6a0596e73330bea06937bd69770a653ee8e4f399ff270d365022be54'
r=json.loads(p.read_text());docs=r['docs'];B=sum(d['arg_bytes'] for d in docs); assert B==134943
for L in (1024,32768):
    rows=[d['by_order'][f'{L}-arg'] for d in docs]; miss={k:[c[k][0]-c[k][1] for c in rows] for k in ('2','4','8')}; M=sum(map(sum,miss.values())); ceiling=-math.expm1(-.1*B/M*math.log(2))
    print(L,'arg bytes',B,'wrong active by order:',{k:sum(v) for k,v in miss.items()},'total',M,'largest constant not ruled out at .100:',round(ceiling,7))
    for w in (.2,.31,.5,.65,.8,.9,.95):
        cost=-math.log2(1-w); doc=[sum(v[i] for v in miss.values())*cost for i in range(len(docs))];floor=sum(doc)/B;loo=[(sum(doc)-v)/(B-d['arg_bytes']) for d,v in zip(docs,doc)];print(L,w,'pooled floor, leave-one-session-out range, sessions over .100:',round(floor,7),round(min(loo),7),round(max(loo),7),sum(v>.1*d['arg_bytes'] for v,d in zip(doc,docs)))
    assert abs(-math.log2(1-ceiling)*M/B-.1)<1e-12
