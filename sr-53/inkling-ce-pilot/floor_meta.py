"""Stock packed-document indexing, skipping position arithmetic below the configured floor."""
import torch


def with_floor_shortcut(native):
    def build(cu,n_tokens,n_floor,alpha):
        if not 0<n_tokens<=n_floor:return native(cu,n_tokens,n_floor,alpha)
        idx=torch.arange(n_tokens,device=cu.device,dtype=torch.int32)
        seg=torch.searchsorted(cu[1:],idx,right=True)
        start,end=cu[seg],cu[seg+1]
        # Each document position + 1 is <= n_tokens; native log(clamp(...)) is zero.
        scale=torch.ones(n_tokens,dtype=torch.float32,device=cu.device)
        masks=tuple((seg[k:]==seg[:-k]).float().unsqueeze(-1) for k in (1,2,3))
        return start,end,scale,*masks
    return build
