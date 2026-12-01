"""Alternative coefficient layout for the owner's full-attention dynamic K/V conv."""
import torch
import torch.nn.functional as F


def dynamic_sconv_tap_major(x,dyn_in,static_w3,w_proj,same1,same2,same3,num_heads):
    n,c=x.shape; hd=c//num_heads; xf=x.float()
    dw=F.linear(dyn_in.to(torch.bfloat16),w_proj.to(torch.bfloat16)).float().view(n,num_heads,4)
    # Make the small projected coefficient array contiguous in lag-major order.
    dw=dw.permute(2,0,1).contiguous().unsqueeze(-1)
    w=(static_w3.float().reshape(4,1,num_heads,hd)+dw).reshape(4,n,c)
    y=xf*w[0]
    if n>1:y=y+F.pad(xf[:-1]*same1,(0,0,1,0))*w[1]
    if n>2:y=y+F.pad(xf[:-2]*same2,(0,0,2,0))*w[2]
    if n>3:y=y+F.pad(xf[:-3]*same3,(0,0,3,0))*w[3]
    return ((y+xf)*(1.0/3.0)).to(x.dtype)
