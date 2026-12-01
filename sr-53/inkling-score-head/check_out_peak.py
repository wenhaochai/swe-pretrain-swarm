"""Linux fresh-process high-water RSS for multi-tile BF16 inference heads."""
import hashlib,json,resource,subprocess,sys
from pathlib import Path


def sample(label):
    import torch
    sys.path.insert(0,str(Path(__file__).resolve().parent))
    from score_head import score_head
    from out_head import out_head
    torch.set_num_threads(1);torch.manual_seed(5351)
    h=torch.randn(1025,32).bfloat16();w=torch.randn(128256,32)
    rss=lambda:resource.getrusage(resource.RUSAGE_SELF).ru_maxrss/1024
    before=rss();out={'copy':score_head,'direct':out_head}[label](h,w,512);peak=rss()
    assert out.shape==(1025,128256) and out.is_contiguous() and out.dtype==torch.bfloat16
    digest=hashlib.sha256()
    for row in out.split(16):digest.update(row.view(torch.uint8).numpy())
    return dict(label=label,before_mib=before,peak_mib=peak,sha256=digest.hexdigest())


if __name__=='__main__':
    if len(sys.argv)>1:print(json.dumps(sample(sys.argv[1])))
    else:
        rows=[]
        for label in ('copy','direct','direct','copy'):
            r=json.loads(subprocess.check_output([sys.executable,'-I','-B',__file__,label]));print(json.dumps(r),flush=True);rows.append(r)
        assert len({r['sha256'] for r in rows})==1
        print('paired copy minus direct peak MiB',rows[0]['peak_mib']-rows[1]['peak_mib'],rows[3]['peak_mib']-rows[2]['peak_mib'])
