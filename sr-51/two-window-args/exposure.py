"""Conservative lower bound on remaining epoch-zero optimizer updates."""
from fractions import Fraction as F
from math import ceil,floor
import json,re,sys

def bound(status):
    r=status['returned'];assert status['state']=='completed' and status['job']==0 and r['ok'] and r['submission_sha256']=='59dfd4bb2f7d323bb773e3239cc39b5f3c3f9ed68f278c48c64b160b220797c6';log=r['log_tail']
    def stage(i):
        m=re.search(rf'\[stage-> {i}\].*?step=(\d+) -> T=(\d+) B=(\d+).*?cursor ep=0, frac=(\d+\.\d{{3}})\)',log);return int(m[1]),int(m[2]),int(m[3]),F(m[4])
    a,t,b,_=stage(2);c,u,d,frac=stage(3);end=int(re.search(r'\[done\] Inkling2Mini steps=(\d+)',log)[1]);assert t==u and d==2*b
    # Stage 2 started at a nonnegative position. At handoff its position is at least c-a.
    upper=frac+F(1,2000);n2=ceil((c-a)/upper);n3=ceil(n2/2);remain=ceil((1-upper)*n3-F(1,2));assert remain>end-c
    return dict(stage2_min_batches=n2,stage3_min_batches=n3,min_remaining_at_handoff=remain,consumed_after_handoff=end-c,changed_optimizer_batches=0)
if __name__=='__main__':print(json.dumps(bound(json.load(sys.stdin)),indent=2))
