"""Factor embedding magnitude and head/embedding alignment at scratch initialization."""
import argparse
import math
from pathlib import Path
import sys
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'inkling2-static-temperature'))
from probe import S, bpb, targets, torch


def run(seed):
    cls=S.ScreenedNextTInkling
    original=cls.init_weights
    data=S.build_windows(independent_panel=True)
    scores={}
    for mode in ('stock','head','scale','joint'):
        @torch.no_grad()
        def initialize(net,seed):
            original(net,seed)
            emb=net.base.embed.weight
            head=net.base.lm_head.weight
            root=math.sqrt(emb.shape[1])
            torch.testing.assert_close(emb*root,head,atol=0,rtol=0)
            state=torch.get_rng_state()
            if mode in ('head','joint'):
                gen=torch.Generator(device=head.device).manual_seed(seed+100003)
                torch.nn.init.trunc_normal_(head,0.,1.,-3.,3.,generator=gen)
                head.div_(root)
            if mode in ('scale','joint'):
                emb.mul_(root)
            cosine=torch.nn.functional.cosine_similarity(emb.flatten(),head.flatten(),dim=0).item()
            ratio=(emb.norm()/head.norm()).item()
            assert abs(cosine-(0 if mode in ('head','joint') else 1))<0.02
            assert abs(ratio/(1 if mode in ('scale','joint') else 1/root)-1)<0.02
            assert torch.equal(state,torch.get_rng_state())
            print(f'init seed={seed} arm={mode} cosine={cosine:.6f} norm_ratio={ratio:.6f}',flush=True)

        def report(net,data):
            net.eval(); p=targets(net,data['test'],data['pb_lens'])
            scores[mode]=bpb(p,1.)
            print(f'seed={seed} arm={mode} rows={len(p[1])} bytes={p[2]} bpb={scores[mode]:.8f}',flush=True)

        with patch.object(cls,'init_weights',initialize):
            S.run_arm(S.ARMS_12L[0]._replace(steps=108),seed,data,after_train=report)
    s,h,e,j=(scores[k] for k in ('stock','head','scale','joint'))
    print(f'seed={seed} mean_head_effect={(h-s+j-e)/2:.8f} mean_scale_effect={(e-s+j-h)/2:.8f} interaction={j-h-e+s:.8f} joint_wins={sum(j<v for v in (s,h,e))}/3',flush=True)


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--seed',type=int,required=True,choices=(83,149))
    run(ap.parse_args().seed)
