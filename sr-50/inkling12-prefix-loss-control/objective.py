"""Original row-local indices; weights normalize jointly across the two rows."""
import numpy as np
import torch
from torch.nn import functional as F


def targets(rows):
    pred, label, weight = [], [], []
    for i, (x, n, arg) in enumerate(rows):
        assert n == len(x) == 384 and np.all((289 <= arg) & (arg < n))
        pred.append(np.arange(i*n+288, i*n+383, dtype=np.int64))
        label.append(x[289:n]); w = np.full(95, .28, dtype=np.float32)
        w[arg-289] = 1; weight.append(w)
    return tuple(torch.from_numpy(np.concatenate(v)) for v in (pred, label, weight))


def weighted_ce(logits, y, w):
    return (F.cross_entropy(logits, y, reduction='none') * w).sum() / w.sum()


def digest(h, y, w):
    h.update(y.numpy().astype('<i8').tobytes()); h.update(w.numpy().astype('<f4').tobytes())


def toy():
    # Two packed rows, different argument density and distinct labels on each side of boundary.
    rng = np.random.RandomState(17); ids = rng.randint(0, 11, (2,384)); ids[:,0]=10
    ids[:,[288,289,382,383]]=[[1,2,3,4],[5,6,7,8]]
    arg = [np.array([289,383]), np.arange(300,346)]
    p,y,w = targets([(x,384,a) for x,a in zip(ids,arg)])
    z = rng.randn(768,11); t = torch.tensor(z,requires_grad=True)
    loss = weighted_ce(t[p],y,w); loss.backward()
    # Independent scalar softmax/NLL + analytical full-logit gradient. No CE or autograd here.
    g = np.zeros_like(z); den=num=0.; expected=[]
    for row in range(2):
        for j in range(1,384):
            if j <= 288: continue
            k=row*384+j-1; expected.append(k); v=ids[row,j]; a=1 if j in arg[row] else float(np.float32(.28))
            ex=np.exp(z[k]-z[k].max()); prob=ex/ex.sum(); num-=a*np.log(prob[v]); den+=a
            g[k]=a*prob; g[k,v]-=a
    assert p.tolist()==expected and len(expected)==190 and np.array_equal(y.numpy(),ids[:,-95:].ravel())
    assert np.allclose(t.grad.numpy(),g/den,rtol=2e-7,atol=1e-11) and abs(loss.item()-num/den)<5e-7
    assert np.count_nonzero(t.grad.numpy()[np.setdiff1d(np.arange(768),expected)])==0
    return dict(loss=loss.item(),reference=num/den,max_gradient_error=float(np.abs(t.grad.numpy()-g/den).max()),selected=190)
