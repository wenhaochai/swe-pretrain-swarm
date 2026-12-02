"""Private-buffer AdamH update for the native contiguous FP32 Inkling head."""
import torch


@torch.no_grad()
def adamh(W, g, mu, nu, lr, b1, b2, bc1, bc2, eps):
    mu.lerp_(g, 1 - b1)
    nu.mul_(b2).addcmul_(g, g, value=1 - b2)
    den = (nu / bc2).sqrt_().add_(eps)
    u = (mu / bc1).div_(den)
    del den
    P = W[None]
    u = u[None]
    pn = torch.linalg.matrix_norm(P, keepdim=True)
    un = torch.linalg.matrix_norm(u, keepdim=True).clamp_(min=1e-10)
    u.mul_(lr).mul_(pn).div_(un)
    P.sub_(u)
    P.div_(torch.linalg.matrix_norm(P, keepdim=True).clamp_(min=1e-10)).mul_(pn)
