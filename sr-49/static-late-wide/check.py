"""CPU smoke, not packaged: shrink windows so their order matters on a short TRAIN excerpt."""
import json, sys
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent/'recipe'))
import model as M


def main():
    torch.set_num_threads(1)
    ids = np.memmap('/data/train/tokens.bin', mode='r', dtype=np.uint32)[:97]
    _, tokens = np.unique(ids, return_inverse=True)
    x = torch.tensor(tokens[:-1]).long()[None]; y = torch.tensor(tokens[1:]).long()
    schedule = tuple(M.CONFIG['window_schedule']); assert schedule == (1024,2048,4096,2048,8192,-1)
    small = tuple(w//256 if w>0 else w for w in schedule)
    c = dict(M.CONFIG, window_schedule=small, heads=4, kv_heads=4, hidden=64, head_dim=64, mlp_dim=96, layers=12, vocab=int(tokens.max())+2, eos_id=int(tokens.max())+1)
    net=M.MHGAU(c); net.reset_parameters(0); assert [b.window for b in net.layers]==list(small)*2
    opt=torch.optim.AdamW(net.parameters(), lr=.001); scorer=M._M(net,None,torch.device('cpu'),96)
    co,si=scorer._rope; cu,mx,pos,keep=M.doc_boundaries_and_pos(x,c['eos_id']); losses=[]
    for step in range(5):
        opt.zero_grad(); h=net.hidden(x.flatten(),co[pos],si[pos],keep,cu,mx); loss=F.cross_entropy(net.lm_head(h),y); assert loss.isfinite(); losses.append(loss.item()); loss.backward(); opt.step()
    assert losses[-1]<losses[0]; net.eval(); z=scorer.logits(x); suffix=x.clone(); suffix[:,60:]=0; b=scorer.logits(suffix)
    torch.testing.assert_close(z[:,:60],b[:,:60],atol=1e-5,rtol=1e-5); assert torch.equal(z,scorer.logits(x))
    print(json.dumps(dict(losses=losses,prefix_max_diff=(z[:,:60]-b[:,:60]).abs().max().item(),repeat_equal=True,windows=small)))

if __name__=='__main__': main()
