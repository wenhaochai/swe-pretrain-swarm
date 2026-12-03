"""Compute the interaction from the measured 2x2, not from separate baselines."""
import json
import sys


def summarize(rows):
    out=[]
    if len(rows)!=12 or len({r['out_grad_hash'] for r in rows})!=1:
        raise ValueError('incomplete study or changed output/gradients')
    for policy in ('off','split','whole'):
        rs=[r for r in rows if r['policy']==policy]
        if any((r['site'],r['n'],r['d'],r['active_grads'])!=('joint',128,64,263) for r in rs):
            raise ValueError('non-comparable trunk')
        sizes={tuple(r['budget']):r['live_hook_storage_bytes'] for r in rs}
        if len(rs)!=4 or set(sizes)!={(1.,1.),(.75,1.),(1.,.875),(.75,.875)}:
            raise ValueError('missing or duplicated treatment')
        base=sizes[1.,1.]; mlp=base-sizes[.75,1.]; attn=base-sizes[1.,.875]; both=base-sizes[.75,.875]
        out.append(dict(policy=policy,base_bytes=base,mlp_saved=mlp,attn_post_saved=attn,
                        jointly_saved=both,interaction_bytes=both-mlp-attn))
    return out


if __name__=='__main__':
    with open(sys.argv[1]) as f: print(json.dumps(summarize(list(map(json.loads,f))),indent=2))
