"""Tiny deterministic next-token training smoke, not a dev or full-trunk evaluation."""
import hashlib
import numpy as np
import torch
import torch.nn.functional as F


def replay(directory, seed):
    x=np.memmap(directory/'merged.u16',np.uint16,'r'); c=np.memmap(directory/'merged_cats.u8',np.uint8,'r')
    torch.set_num_threads(1); torch.manual_seed(seed)
    net=torch.nn.Sequential(torch.nn.Embedding(256,32),torch.nn.Linear(32,256)); opt=torch.optim.AdamW(net.parameters(),lr=.001)
    weights=torch.tensor([.1,.04,.28,.20,.28,.36,1.24,.96,.42]); rng=np.random.default_rng(seed); losses=[]
    for _ in range(8):
        lo=rng.integers(len(x)-513); ids=torch.from_numpy((x[lo:lo+513]%256).astype(np.int64)); w=weights[c[lo+1:lo+513].astype(np.int64)]; ce=F.cross_entropy(net(ids[:-1]),ids[1:],reduction='none'); loss=(ce*w).sum()/w.sum();opt.zero_grad();loss.backward();opt.step();losses.append(loss.item())
    h=hashlib.sha256()
    for p in net.parameters(): h.update(p.detach().numpy().tobytes())
    return dict(losses=losses,final_hash=h.hexdigest())
