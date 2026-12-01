"""Latest previous continuation for each canonical suffix, in the current window/document."""
import torch

@torch.no_grad()
def target_odds(ids, target, pos, canon, escaped):
    x=canon[ids]; n=len(ids); loc=torch.arange(n, device=ids.device)
    # Stable chronological sort within each hash yields the previous occurrence in one pass.
    h=x+1; odds=torch.zeros_like(x,dtype=torch.float32)
    for k in range(1,9):
        if k>1: h=h*1000003+torch.roll(x,k-1)+1
        if k not in (2,4,8): continue
        order=h.argsort(stable=True); prev=torch.empty_like(order); prev[order]=order.roll(1)
        legal=(prev<loc)&(prev>=loc-pos+k-1)&(h==h[prev]); j=(prev+1).clamp_max(n-1)
        right=(target==ids[j]).float()*.85+(target==escaped[ids[j]]).float()*.15
        # Higher orders supersede lower orders only if a matching prefix exists.
        odds=torch.where(legal,right*{2:.5,4:2.,8:5.}[k],odds)
    return odds
