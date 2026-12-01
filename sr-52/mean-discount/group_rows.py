"""Train-only CPU diagnostic: reassign the same 16 rows to four optimizer updates."""
import argparse
import hashlib
from pathlib import Path
import sys
import numpy as np
import torch


def regroup(loader,device,eos,seed,mode):
    import model
    rng=np.random.default_rng((seed,5204))
    assert device.type=='cpu' and loader.bl==4 and loader.T==256
    while True:
        batches=[]
        for _ in range(4):
            batch=loader.next(device)
            batches.append([batch[i].reshape(4,256).clone() for i in (0,3,4,5,6,7)])
        ids,pos,keep,tgt,cat,valid=[torch.cat(col) for col in zip(*batches)]
        scores=(((cat==6)|(cat==7))&valid).sum(1).numpy()
        order=np.argsort(-scores,kind='stable').reshape(4,4)
        if mode=='spread':
            order[1::2]=order[1::2,::-1].copy();order=order.T
        else: assert mode=='cluster'
        order=order[rng.permutation(4)]
        assert sorted(order.ravel())==list(range(16))
        digest=hashlib.sha256();[digest.update(t.numpy().tobytes()) for t in (ids,pos,keep,tgt,cat,valid)]
        print('[block]',digest.hexdigest(),flush=True)
        for idx in order:
            x=ids[idx];cu,mx,p,k=model.doc_boundaries_and_pos_np(x.numpy(),eos_id=eos)
            assert np.array_equal(p,pos[idx].numpy().ravel()) and np.array_equal(k,keep[idx].numpy().ravel())
            yield (x.ravel(),torch.from_numpy(cu),mx,*(t[idx].ravel() for t in (pos,keep,tgt,cat,valid)))


def prepare(base,dst):
    sys.path.insert(0,str(Path(__file__).resolve().parent));from audit_steps import instrument
    instrument(base,dst);(dst/'group_rows.py').write_bytes(Path(__file__).read_bytes());p=dst/'train.py';s=p.read_text()
    for old,new in [('        first_batch = loader.next(device)','        from group_rows import regroup\n        grouped = regroup(loader, device, ctok.eos_id, args.seed, os.environ["GROUP_ROWS"])\n        first_batch = next(grouped)'),('batch_cur = first_batch if step == 1 else loader.next(device)','batch_cur = first_batch if step == 1 else next(grouped)')]:
        assert s.count(old)==1;s=s.replace(old,new)
    p.write_text(s)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('base',type=Path);p.add_argument('dst',type=Path);prepare(**vars(p.parse_args()))
