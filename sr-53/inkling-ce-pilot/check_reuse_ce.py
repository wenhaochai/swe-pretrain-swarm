"""Compare full and uneven indexed CE tiles in isolated Linux CPU processes."""
import hashlib,json,resource,subprocess,sys,time
from pathlib import Path


def sample(label):
    import torch
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from indexed_ce import ce_chunk
    from reuse_ce import reuse_ce
    torch.set_num_threads(1);torch.manual_seed(5352)
    W=torch.randn(128256,512,dtype=torch.bfloat16);h=torch.randn(511,512,dtype=torch.bfloat16)
    y=torch.randint(len(W),(511,));w=torch.rand(511);w[::17]=0;inv=w.sum().reciprocal()
    out=h.new_empty(256,len(W));dig=hashlib.sha256();elapsed=[]
    for i in (0,256):
        s=slice(i,i+256);buf=out[:len(y[s])];t=time.perf_counter()
        loss={'baseline':ce_chunk,'reuse':reuse_ce}[label](h[s],W,y[s],w[s],inv,buf);elapsed.append(time.perf_counter()-t)
        for v in (loss,buf):dig.update(v.reshape(-1).view(torch.uint8).numpy())
    return dict(label=label,peak_mib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024,seconds=elapsed,digest=dig.hexdigest())


if __name__=='__main__':
    if len(sys.argv)>1:print(json.dumps(sample(sys.argv[1])))
    else:
        rows=[]
        for label in ('baseline','reuse','reuse','baseline'):
            r=json.loads(subprocess.check_output([sys.executable,'-I','-B',__file__,label]));print(json.dumps(r),flush=True);rows.append(r)
        assert len({r['digest'] for r in rows})==1
        print('paired peak savings MiB',rows[0]['peak_mib']-rows[1]['peak_mib'],rows[3]['peak_mib']-rows[2]['peak_mib'])
