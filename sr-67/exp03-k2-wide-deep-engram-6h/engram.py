"""Dual-Site Canonical O(1) Hashed N-Gram Memory (`LazyEngram`) + 8-GPU Owner-Sharded `SparseLazyEngramOptimizer`.

Ported from `sr-23/exp01-lazyengram-32k-ugau` (Cheng et al. 2026 Engram; Svenstrup et al. 2017 Hash Embeddings;
Duchi et al. 2011 & Kingma & Ba 2015 Sparse LazyAdam).
Strictly causal (reads only `ids[t], ids[t-1], ids[t-2], ids[t-3]` within document boundaries `doc_keep`)
with zero dense `[R_tot, E]` gradient allocation (`1.88 GB` total VRAM per GPU for `537M` parameters).
"""
import numpy as np
import torch
import torch.distributed as dist

# Overflow-free 43-bit odd primes (`4 * 65537 * M_k < 2^62 < INT64_MAX`, bit-exact across CPU & CUDA!)
_ENG_P0 = 9617489410033
_ENG_P1 = 12980742146337
_ENG_P2 = 15485863000019
_ENG_P3 = 16999999999981
_ENG_MIX = 2654435761


def _avalanche_hash(acc: torch.Tensor, mask: int) -> torch.Tensor:
    h = acc ^ (acc >> 21)
    h = ((h & 0x7FFFFFFF) * _ENG_MIX) ^ (h >> 31)
    return (h ^ (h >> 17)) & mask


def build_engram_canon_tables(tok, vocab_size: int, build_transducer_fn, re_gutter_bytes, copy_tok_cls):
    """Builds cross-view canonical & `cat -n` gutter+indent coalescing LUTs strictly from `tok`'s vocabulary."""
    _, _, canon_lut, _ = build_transducer_fn(tok, vocab_size)
    canon_i32 = canon_lut.astype(np.int32)
    gutter_bool = np.zeros(vocab_size, dtype=bool)
    nl_indent_i32 = np.full(vocab_size, -1, dtype=np.int32)
    if not isinstance(tok, copy_tok_cls):
        return canon_i32, gutter_bool, nl_indent_i32

    specials_set = set(tok.special_tokens.values())
    mr = tok.mergeable_ranks
    for b_seq, tid in mr.items():
        tid_i = int(tid)
        if tid_i < 0 or tid_i >= vocab_size or tid_i in specials_set or not b_seq:
            continue
        if re_gutter_bytes.match(b_seq) is not None:
            gutter_bool[tid_i] = True
        elif all(ch in (32, 9) for ch in b_seq):
            comb_id = mr.get(b"\n" + b_seq, -1)
            if 0 <= comb_id < vocab_size and comb_id not in specials_set:
                nl_indent_i32[tid_i] = int(canon_i32[comb_id])
    return canon_i32, gutter_bool, nl_indent_i32


def compute_engram_indices(
    ids_flat: torch.Tensor,
    dk_flat: torch.Tensor,
    canon_lut: torch.Tensor,
    gutter_mask: torch.Tensor,
    nl_indent_lut: torch.Tensor,
    num_buckets: int = 524288,
) -> torch.Tensor:
    """Strictly causal document-masked 4-head n-gram lookup indices (`[N, 4]` int64 in `[0, 4 * num_buckets)`)."""
    N = ids_flat.shape[0]
    dev = ids_flat.device
    if N == 0:
        return torch.zeros((0, 4), dtype=torch.long, device=dev)
    SENT = 65537
    B_eng = int(num_buckets)
    mask = B_eng - 1

    t0 = ids_flat.to(torch.long)
    dk1 = dk_flat.reshape(N).bool().clone()
    dk1[0] = False
    dk2 = torch.zeros_like(dk1)
    if N > 1:
        dk2[1:] = dk1[1:] & dk1[:-1]
    dk3 = torch.zeros_like(dk1)
    if N > 2:
        dk3[2:] = dk2[2:] & dk1[:-2]

    p1 = torch.full((N,), SENT, dtype=torch.long, device=dev)
    p2 = torch.full((N,), SENT, dtype=torch.long, device=dev)
    p3 = torch.full((N,), SENT, dtype=torch.long, device=dev)
    if N > 1:
        p1[1:] = torch.where(dk1[1:], t0[:-1], SENT)
    if N > 2:
        p2[2:] = torch.where(dk2[2:], t0[:-2], SENT)
    if N > 3:
        p3[3:] = torch.where(dk3[3:], t0[:-3], SENT)

    s2 = t0 * _ENG_P0 + p1 * _ENG_P1
    s3 = s2 + p2 * _ENG_P2
    s4 = s3 + p3 * _ENG_P3
    h0 = _avalanche_hash(s2, mask)
    h1 = _avalanche_hash(s3, mask) + B_eng
    h2 = _avalanche_hash(s4, mask) + (2 * B_eng)

    # Head 3: Gutter-coalesced cross-view canonical 3-gram (100% causal: reads only t, t-1, t-2, t-3 within doc!)
    c_raw = canon_lut.index_select(0, t0).to(torch.long)
    nl_ind = nl_indent_lut.index_select(0, t0).to(torch.long)
    prev_is_gut = torch.zeros_like(dk1)
    if N > 1:
        prev_is_gut[1:] = dk1[1:] & gutter_mask.index_select(0, t0[:-1])
    coalesced = prev_is_gut & (nl_ind >= 0)
    c0 = torch.where(coalesced, nl_ind, c_raw)

    c_m1 = torch.full((N,), SENT, dtype=torch.long, device=dev)
    c_m2 = torch.full((N,), SENT, dtype=torch.long, device=dev)
    c_m3 = torch.full((N,), SENT, dtype=torch.long, device=dev)
    if N > 1:
        c_m1[1:] = torch.where(dk1[1:], c0[:-1], SENT)
    if N > 2:
        c_m2[2:] = torch.where(dk2[2:], c0[:-2], SENT)
    if N > 3:
        c_m3[3:] = torch.where(dk3[3:], c0[:-3], SENT)

    prev_coal = torch.zeros_like(dk1)
    if N > 1:
        prev_coal[1:] = dk1[1:] & coalesced[:-1]

    cp1 = torch.where(coalesced, c_m2, c_m1)
    cp2 = torch.where(coalesced | prev_coal, c_m3, c_m2)
    sc3 = c0 * _ENG_P1 + cp1 * _ENG_P2 + cp2 * _ENG_P3
    h3 = _avalanche_hash(sc3, mask) + (3 * B_eng)

    return torch.stack([h0, h1, h2, h3], dim=1)


class _EngramLookupFn(torch.autograd.Function):
    """O(1) sparse gather across 4 Engram tables with zero dense `[R_tot, E]` gradient allocation."""

    @staticmethod
    def forward(ctx, anchor: torch.Tensor, engram_weight: torch.Tensor, idx_4: torch.Tensor, grad_box):
        N, H_eng = idx_4.shape
        if N == 0:
            e_sum = torch.zeros((0, engram_weight.shape[1]), dtype=anchor.dtype, device=anchor.device)
        else:
            gathered = engram_weight.index_select(0, idx_4.reshape(-1)).view(N, H_eng, -1)
            e_sum = gathered.sum(dim=1).to(anchor.dtype)
        if grad_box is not None and anchor.requires_grad:
            ctx.save_for_backward(idx_4)
            ctx.grad_box = grad_box
        else:
            ctx.grad_box = None
        return anchor, e_sum

    @staticmethod
    def backward(ctx, d_anchor, de_sum):
        if ctx.grad_box is not None and de_sum is not None:
            (idx_4,) = ctx.saved_tensors
            ctx.grad_box.append((idx_4, de_sum.detach()))
        return d_anchor, None, None, None


class SparseLazyEngramOptimizer:
    """8-GPU Owner-Sharded Sparse LazyAdam for O(1) Canonical Engram."""

    def __init__(
        self,
        model,
        rank: int = 0,
        world: int = 1,
        betas=(0.9, 0.99),
        eps: float = 1e-8,
        max_grad_rms: float = 1.0,
        max_row_rms: float = 0.50,
    ):
        self.model = model
        self.rank = int(rank)
        self.world = int(world)
        self.b1 = float(betas[0])
        self.b2 = float(betas[1])
        self.eps = float(eps)
        self.max_grad_rms = float(max_grad_rms)
        self.max_row_rms = float(max_row_rms)

        w = model.engram_weight
        self.dev = w.device
        self.R_tot, self.E = w.shape
        assert self.R_tot % max(1, self.world) == 0, f"engram rows {self.R_tot} must be divisible by world={self.world}"
        self.R_sh = self.R_tot // max(1, self.world)
        self.row_lo = self.rank * self.R_sh
        self.row_hi = self.row_lo + self.R_sh

        self.P_sh = w.detach()[self.row_lo:self.row_hi].float().clone().contiguous()
        self.m_sh = torch.zeros_like(self.P_sh)
        self.v_sh = torch.zeros_like(self.P_sh)
        self.step_sh = torch.zeros((self.R_sh,), dtype=torch.int32, device=self.dev)
        if self.world > 1:
            self.split_bounds = torch.arange(1, self.world, dtype=torch.long, device=self.dev) * self.R_sh
        else:
            self.split_bounds = None
        self._ema_P_sh = None
        self._ema_count = 0

    @torch.no_grad()
    def clear_grads(self):
        self.model._engram_grad_box.clear()

    @torch.no_grad()
    def reset_from_model(self):
        self.P_sh.copy_(self.model.engram_weight.detach()[self.row_lo:self.row_hi].float())
        self.m_sh.zero_()
        self.v_sh.zero_()
        self.step_sh.zero_()
        self._ema_P_sh = None
        self._ema_count = 0
        self.model._engram_grad_box.clear()

    @torch.no_grad()
    def step(self, lr_engram: float) -> int:
        entries = list(self.model._engram_grad_box)
        self.model._engram_grad_box.clear()
        if lr_engram <= 0.0:
            return 0

        dev = self.dev
        world = self.world
        use_dist = dist.is_initialized() and world > 1
        is_nccl = use_dist and (dist.get_backend() == "nccl")

        if entries:
            idx_all = torch.cat([ix.reshape(-1) for ix, _ in entries], dim=0)
            g_parts = []
            for ix, de in entries:
                h_e = ix.shape[1]
                g_parts.append(de.float().unsqueeze(1).expand(-1, h_e, -1).reshape(-1, self.E))
            g_all = torch.cat(g_parts, dim=0)
            uniq_idx, inv = torch.unique(idx_all, sorted=True, return_inverse=True)
            loc_g = torch.zeros((uniq_idx.numel(), self.E), dtype=torch.float32, device=dev)
            loc_g.index_add_(0, inv, g_all)
            if use_dist:
                loc_g.mul_(1.0 / float(world))
        else:
            uniq_idx = torch.zeros((0,), dtype=torch.long, device=dev)
            loc_g = torch.zeros((0, self.E), dtype=torch.float32, device=dev)

        if not use_dist:
            recv_idx = uniq_idx
            recv_g = loc_g
        elif is_nccl:
            cuts = torch.searchsorted(uniq_idx, self.split_bounds)
            send_counts = torch.empty((world,), dtype=torch.long, device=dev)
            send_counts[0] = cuts[0]
            if world > 2:
                send_counts[1:-1] = cuts[1:] - cuts[:-1]
            send_counts[-1] = uniq_idx.numel() - cuts[-1]
            recv_counts = torch.empty_like(send_counts)
            dist.all_to_all_single(recv_counts, send_counts)
            s_list = send_counts.cpu().tolist()
            r_list = recv_counts.cpu().tolist()
            tot_recv = sum(r_list)
            recv_idx = torch.empty((tot_recv,), dtype=torch.long, device=dev)
            recv_g = torch.empty((tot_recv, self.E), dtype=torch.float32, device=dev)
            if tot_recv > 0 or sum(s_list) > 0:
                dist.all_to_all_single(recv_idx, uniq_idx, output_split_sizes=r_list, input_split_sizes=s_list)
                dist.all_to_all_single(recv_g, loc_g, output_split_sizes=r_list, input_split_sizes=s_list)
        else:
            n_loc_t = torch.tensor([uniq_idx.numel()], dtype=torch.long, device=dev)
            n_all_t = [torch.zeros_like(n_loc_t) for _ in range(world)]
            dist.all_gather(n_all_t, n_loc_t)
            counts = [int(x.item()) for x in n_all_t]
            max_c = max(max(counts), 1)
            pad_idx = torch.zeros((max_c,), dtype=torch.long, device=dev)
            pad_g = torch.zeros((max_c, self.E), dtype=torch.float32, device=dev)
            if uniq_idx.numel() > 0:
                pad_idx[:uniq_idx.numel()] = uniq_idx
                pad_g[:uniq_idx.numel()] = loc_g
            ag_idx = [torch.empty_like(pad_idx) for _ in range(world)]
            ag_g = [torch.empty_like(pad_g) for _ in range(world)]
            dist.all_gather(ag_idx, pad_idx)
            dist.all_gather(ag_g, pad_g)
            parts_i, parts_g = [], []
            for rk, c_rk in enumerate(counts):
                if c_rk > 0:
                    ix_rk = ag_idx[rk][:c_rk]
                    m_rk = (ix_rk >= self.row_lo) & (ix_rk < self.row_hi)
                    if m_rk.any():
                        parts_i.append(ix_rk[m_rk])
                        parts_g.append(ag_g[rk][:c_rk][m_rk])
            recv_idx = torch.cat(parts_i, dim=0) if parts_i else torch.zeros((0,), dtype=torch.long, device=dev)
            recv_g = torch.cat(parts_g, dim=0) if parts_g else torch.zeros((0, self.E), dtype=torch.float32, device=dev)

        if recv_idx.numel() > 0:
            loc_rows = recv_idx - self.row_lo
            own_rows, own_inv = torch.unique(loc_rows, sorted=True, return_inverse=True)
            g_own = torch.zeros((own_rows.numel(), self.E), dtype=torch.float32, device=dev)
            g_own.index_add_(0, own_inv, recv_g)

            g_rms = g_own.square().mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-12)
            g_own.mul_(torch.clamp(self.max_grad_rms / g_rms, max=1.0))

            st_new = self.step_sh.index_select(0, own_rows) + 1
            self.step_sh.index_copy_(0, own_rows, st_new)
            st_f = st_new.to(torch.float32).unsqueeze(-1)

            m_cur = self.m_sh.index_select(0, own_rows)
            v_cur = self.v_sh.index_select(0, own_rows)
            p_cur = self.P_sh.index_select(0, own_rows)

            m_cur.lerp_(g_own, 1.0 - self.b1)
            v_cur.lerp_(g_own.square(), 1.0 - self.b2)

            bc1 = 1.0 - torch.pow(self.b1, st_f)
            bc2 = 1.0 - torch.pow(self.b2, st_f)
            upd = (m_cur / bc1) / ((v_cur / bc2).sqrt().add_(self.eps))
            p_cur.add_(upd, alpha=-float(lr_engram))

            p_rms = p_cur.square().mean(dim=-1, keepdim=True).sqrt().clamp(min=1e-12)
            p_cur.mul_(torch.clamp(self.max_row_rms / p_rms, max=1.0))

            self.m_sh.index_copy_(0, own_rows, m_cur)
            self.v_sh.index_copy_(0, own_rows, v_cur)
            self.P_sh.index_copy_(0, own_rows, p_cur)

            own_glob_idx = own_rows + self.row_lo
            own_bf16 = p_cur.to(torch.bfloat16)
        else:
            own_glob_idx = torch.zeros((0,), dtype=torch.long, device=dev)
            own_bf16 = torch.zeros((0, self.E), dtype=torch.bfloat16, device=dev)

        if not use_dist:
            if own_glob_idx.numel() > 0:
                self.model.engram_weight.data.index_copy_(0, own_glob_idx, own_bf16)
            return int(own_glob_idx.numel())

        u_cnt = torch.tensor([own_glob_idx.numel()], dtype=torch.long, device=dev)
        if is_nccl:
            u_all = torch.empty((world,), dtype=torch.long, device=dev)
            dist.all_gather_into_tensor(u_all, u_cnt)
            u_list = u_all.cpu().tolist()
        else:
            u_all_l = [torch.zeros_like(u_cnt) for _ in range(world)]
            dist.all_gather(u_all_l, u_cnt)
            u_list = [int(x.item()) for x in u_all_l]

        max_u = max(u_list)
        if max_u > 0:
            pad_i = torch.zeros((max_u,), dtype=torch.long, device=dev)
            pad_w = torch.zeros((max_u, self.E), dtype=torch.bfloat16, device=dev)
            n_me = own_glob_idx.numel()
            if n_me > 0:
                pad_i[:n_me] = own_glob_idx
                pad_w[:n_me] = own_bf16
            if is_nccl:
                gat_i = torch.empty((world, max_u), dtype=torch.long, device=dev)
                gat_w = torch.empty((world, max_u, self.E), dtype=torch.bfloat16, device=dev)
                dist.all_gather_into_tensor(gat_i, pad_i)
                dist.all_gather_into_tensor(gat_w, pad_w)
                valid_i = [gat_i[rk, :c_rk] for rk, c_rk in enumerate(u_list) if c_rk > 0]
                valid_w = [gat_w[rk, :c_rk] for rk, c_rk in enumerate(u_list) if c_rk > 0]
            else:
                pad_wf = pad_w.float()
                gat_i_l = [torch.empty_like(pad_i) for _ in range(world)]
                gat_wf_l = [torch.empty_like(pad_wf) for _ in range(world)]
                dist.all_gather(gat_i_l, pad_i)
                dist.all_gather(gat_wf_l, pad_wf)
                valid_i = [gat_i_l[rk][:c_rk] for rk, c_rk in enumerate(u_list) if c_rk > 0]
                valid_w = [gat_wf_l[rk][:c_rk].to(torch.bfloat16) for rk, c_rk in enumerate(u_list) if c_rk > 0]
            self.model.engram_weight.data.index_copy_(0, torch.cat(valid_i, dim=0), torch.cat(valid_w, dim=0))
        return int(sum(u_list))

    @torch.no_grad()
    def update_tail_ema(self, decay: float = 0.85):
        if self._ema_P_sh is None:
            self._ema_P_sh = self.P_sh.detach().clone()
            self._ema_count = 1
            return
        self._ema_P_sh.lerp_(self.P_sh, 1.0 - float(decay))
        self._ema_count += 1

    @torch.no_grad()
    def sync_to_model(self, use_ema: bool = True):
        src_sh = self._ema_P_sh if (use_ema and self._ema_P_sh is not None and self._ema_count >= 2) else self.P_sh
        sh_bf16 = src_sh.to(torch.bfloat16).contiguous()
        use_dist = dist.is_initialized() and self.world > 1
        if not use_dist:
            self.model.engram_weight.data.copy_(sh_bf16)
        elif dist.get_backend() == "nccl":
            dist.all_gather_into_tensor(self.model.engram_weight.data, sh_bf16)
        else:
            sh_f = src_sh.float().contiguous()
            parts = [torch.empty_like(sh_f) for _ in range(self.world)]
            dist.all_gather(parts, sh_f)
            self.model.engram_weight.data.copy_(torch.cat(parts, dim=0).to(torch.bfloat16))
