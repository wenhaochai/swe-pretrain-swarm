"""MuonH, from the supplied Inkling 2 Mini training reference."""
import torch
NS_COEFFS = (3.4445, -4.7750, 2.0315)   # "simple"


def newton_schulz(G, steps=5, eps=1e-5):
    """Batched zeropower_via_newtonschulz5 (levanter.optim.util), G [n, r, c] f32 with r <= c."""
    X = G / (torch.linalg.matrix_norm(G, keepdim=True) + eps)
    a, b, c = NS_COEFFS
    for _ in range(steps):
        A = X @ X.mT
        B = b * A + c * (A @ A)
        X = a * X + B @ X
    return X


def norm_preserving(P, U, lr):
    """levanter.optim.util.norm_preserving_update, per matrix of the stack P [n, r, c] (returns the new P)."""
    pn = torch.linalg.matrix_norm(P, keepdim=True)
    un = torch.linalg.matrix_norm(U, keepdim=True).clamp(min=1e-10)
    newp = P - lr * U * pn / un
    return newp / torch.linalg.matrix_norm(newp, keepdim=True).clamp(min=1e-10) * pn


def clip_(grads, max_norm, slots=None):
    norms = torch._foreach_norm(grads)
    if slots is not None:
        # Keep the baseline reduction shape/order, without allocating zero gradients.
        zero = norms[0].new_zeros(())
        active = iter(norms)
        norms = [next(active) if used else zero for used in slots]
    norm = torch.linalg.vector_norm(torch.stack(norms))
    torch._foreach_mul_(grads, torch.clamp(max_norm / norm, max=1.0))
    return norm


def _adamh(W, g, mu, nu, lr, b1, b2, bc1, bc2, eps):
    mu.lerp_(g, 1 - b1)
    nu.mul_(b2).addcmul_(g, g, value=1 - b2)
    u = (mu / bc1) / ((nu / bc2).sqrt() + eps)
    W.copy_(norm_preserving(W[None], u[None], lr)[0])


_adamh_c = _adamh


def freeze_unused_cross_pass(model):
    """Fixed one-pass training only. Call before DDP and optimizer construction."""
    if model.c["loop_num_passes"] == 1:
        model.message_queries.requires_grad_(False)
        for blk in model.layers[model.c["loop_start"]:model.c["loop_end"]]:
            for gate in (blk.q_msg_gate, blk.k_msg_gate, blk.v_msg_gate, blk.mlp_msg_gate):
                gate.requires_grad_(False)


class MuonH:
    @staticmethod
    def block_update(P,U,lr):
        return norm_preserving(P,newton_schulz(U),lr)

    def __init__(self, model, momentum=0.95, beta1=0.9, beta2=0.98, eps=1e-20, max_grad_norm=1.0):
        self.m, self.b1, self.b2, self.eps, self.mgn = momentum, beta1, beta2, eps, max_grad_norm
        all_mats = [p for blk in model.layers for p in blk.parameters() if p.ndim == 2]
        self.mat_slots = None if all(p.requires_grad for p in all_mats) else [p.requires_grad for p in all_mats]
        mats = [p for p in all_mats if p.requires_grad]
        self.muon = mats
        self.buf = [torch.zeros_like(p) for p in mats]
        # batch matrices by orientation-normalized shape [r <= c]
        self.groups = {}
        for i, p in enumerate(mats):
            key = tuple(sorted(p.shape))
            self.groups.setdefault(key, []).append(i)
        self.head = model.lm_head.weight
        self.h_mu, self.h_nu, self.t = torch.zeros_like(self.head), torch.zeros_like(self.head), 0
        # nanotb: route embed + 1-D norms/scales/queries + 3-D AttnRes/message queries and short-conv taps to Adam
        all_adam = [model.embed.weight] + [p for p in model.parameters() if p.ndim != 2]
        self.adam_slots = None if all(p.requires_grad for p in all_adam) else [p.requires_grad for p in all_adam]
        self.adam_params = [p for p in all_adam if p.requires_grad]
        n_all = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert sum(p.numel() for p in self.muon + [self.head] + self.adam_params) == n_all
        self.adam = torch.optim.Adam(self.adam_params, lr=0.0, betas=(beta1, beta2), eps=eps, weight_decay=0.0,
                                     fused=model.embed.weight.is_cuda)

    def state_dict(self):
        return {"buf": self.buf, "h_mu": self.h_mu, "h_nu": self.h_nu, "t": self.t, "adam": self.adam.state_dict()}

    def load_state_dict(self, sd):
        torch._foreach_copy_(self.buf, sd["buf"])
        self.h_mu.copy_(sd["h_mu"]), self.h_nu.copy_(sd["h_nu"])
        self.t = sd["t"]
        self.adam.load_state_dict(sd["adam"])

    @torch.no_grad()
    def step(self, lr, adam_lr, wait=lambda group: None):
        """wait(group) blocks until the gradients of that group ("muon", "head", "adam") are all-reduced."""
        self.t += 1
        stats = {}
        # MuonH
        wait("muon")
        g = [p.grad for p in self.muon]
        stats["gnorm_muon"] = clip_(g, self.mgn, self.mat_slots)
        torch._foreach_mul_(self.buf, self.m)
        torch._foreach_add_(self.buf, g)
        upd = torch._foreach_add(g, torch._foreach_mul(self.buf, self.m))   # nesterov: m * buf + g
        for key, idx in self.groups.items():
            ps = [self.muon[i] for i in idx]
            tr = [p.shape[0] > p.shape[1] for p in ps]
            U = torch.stack([upd[i].mT if t else upd[i] for i, t in zip(idx, tr)])
            P = torch.stack([p.mT if t else p for p, t in zip(ps, tr)])
            newP = self.block_update(P, U, lr)
            for p, t, q in zip(ps, tr, newP.unbind(0)):
                p.copy_(q.mT if t else q)
        # AdamH on lm_head
        wait("head")
        gh = self.head.grad
        stats["gnorm_head"] = clip_([gh], self.mgn)
        _adamh_c(self.head, gh, self.h_mu, self.h_nu, torch.tensor(lr, device=gh.device), self.b1, self.b2,
                 torch.tensor(1 - self.b1 ** self.t, device=gh.device), torch.tensor(1 - self.b2 ** self.t, device=gh.device),
                 self.eps)
        # Adam on embedding + norms + scales + queries + short-conv taps
        wait("adam")
        stats["gnorm_adam"] = clip_([p.grad for p in self.adam_params], self.mgn, self.adam_slots)
        for grp in self.adam.param_groups:
            grp["lr"] = adam_lr
        self.adam.step()
        return stats


