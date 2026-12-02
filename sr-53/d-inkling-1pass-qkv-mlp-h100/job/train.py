"""Matched Inkling 1-pass whole-step diagnostic, not a time-to-quality run.

A and B have independent, identically initialized master weights and MuonH state.
Each pair sees identical train windows and LR, in alternating AB / BA order.
A uses reference projection and MLP stages. B changes only the selected stages.
The last reference checkpoint is scored by the external harness.
"""
import argparse
import datetime
import json
import math
import os
import shutil
import time
import traceback
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ.setdefault("TORCHINDUCTOR_COMPILE_THREADS", "1")
import numpy as np
import torch
import torch.distributed as dist
from nanotb import clock
import model as M
import nanotb_common as NC
import inkling_ckpt
import inkling_inplace_ce

DEFAULT_CANDIDATE = "pack"  # Official judge supplies only --data, --out and --seed.


def parse():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--seed", default=0, type=int)
    p.add_argument("--candidate", choices=("pack", "full"), default=DEFAULT_CANDIDATE)
    p.add_argument("--warmup-pairs", type=int, default=2)
    p.add_argument("--timed-pairs", type=int, default=8)
    p.add_argument("--checkpoint-loop", type=int, choices=(0, 1), default=0)
    p.add_argument("--smoke-cpu", action="store_true", help="Gloo only; tiny architecture, no throughput claim")
    a = p.parse_args()
    if any(n <= 0 or n % 2 for n in (a.warmup_pairs, a.timed_pairs)):
        p.error("warmup-pairs and timed-pairs must both contain complete ABBA cycles (positive, even)")
    return a


def build_arms(candidate, cuda):
    # Capture live call sites, including recompute hooks; keep one dispatch installed
    # through an entire forward/backward. No model or parameter rebinding by an arm.
    if cuda:
        import inkling_attn_fused
        import inkling_attnres
        import inkling_sconv
        inkling_sconv.patch(M)
        M._BLOCK_AR = inkling_attnres.block_attn_res
        M._InklingTritonAttn = inkling_attn_fused.InklingAttnFused
        M.compile_blocks()
    inkling_ckpt.patch(M)
    def bindings():
        return (M.Block.forward, M.build_doc_meta, M._SLIDE_PRE, M._MLP_POST,
                M._mlp_and_sconv, inkling_ckpt._pre, inkling_ckpt._post)
    ref = bindings()
    if candidate == "pack":
        import inkling_pack_control
        inkling_pack_control.patch(M, compile_stages=cuda)
    else:
        import inkling_qkv_fused
        import inkling_mlp_fused
        inkling_qkv_fused.patch(M, ckpt_mod=inkling_ckpt)
        inkling_mlp_fused.patch(M, patch_block=False, ckpt_mod=inkling_ckpt)
    return {"A": ref, "B": bindings()}


def activate(bindings):
    (M.Block.forward, M.build_doc_meta, M._SLIDE_PRE, M._MLP_POST,
     M._mlp_and_sconv, inkling_ckpt._pre, inkling_ckpt._post) = bindings


class Windows:
    """Stock linear permutation of train windows; one CPU batch reused by both arms."""
    def __init__(self, data, T, B, seed):
        self.toks = NC.load_tokens(data, "train")
        offsets = NC.load_offsets(data, "train")[:64]
        assert len(offsets) and (self.toks[offsets[:, 0]] == M.BOS_ID).all()
        assert (self.toks[offsets[:, 1]-1] == M.EOS_ID).all()
        self.T, self.B = T, B
        self.n = len(self.toks) // T
        assert self.n >= B and self.n > 1
        rng = np.random.default_rng(42 + seed)
        while True:
            self.a = int(rng.integers(1, self.n))
            if math.gcd(self.a, self.n) == 1:
                break
        self.b = int(rng.integers(0, self.n))

    def batch(self, step, rank, world, cuda):
        # Each rank computes the same global sparse embedding row union.
        windows = [(self.a * (step * self.B + j) + self.b) % self.n for j in range(self.B)]
        batch = np.stack([self.toks[i*self.T:(i+1)*self.T] for i in windows]).astype(np.int64)
        bl = self.B // world
        local = torch.from_numpy(batch[rank*bl:(rank+1)*bl])
        cu, mx = M.doc_boundaries(local)
        tensors = local.flatten(), cu, torch.from_numpy(np.unique(batch))
        return tuple(t.pin_memory() if cuda else t for t in tensors), mx, windows


def freeze_unused(model):
    assert model.c['loop_num_passes'] == 1
    model.message_queries.requires_grad_(False)
    for block in model.layers[model.c['loop_start']:model.c['loop_end']]:
        for name in ('q_msg_gate', 'k_msg_gate', 'v_msg_gate', 'mlp_msg_gate'):
            getattr(block, name).requires_grad_(False)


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


def clip_(grads, max_norm):
    norm = torch.linalg.vector_norm(torch.stack(torch._foreach_norm(grads)))
    torch._foreach_mul_(grads, torch.clamp(max_norm / norm, max=1.0))
    return norm


def _adamh(W, g, mu, nu, lr, b1, b2, bc1, bc2, eps):
    mu.lerp_(g, 1 - b1)
    nu.mul_(b2).addcmul_(g, g, value=1 - b2)
    u = (mu / bc1) / ((nu / bc2).sqrt() + eps)
    W.copy_(norm_preserving(W[None], u[None], lr)[0])


_adamh_c = _adamh


class MuonH:
    def __init__(self, model, momentum=0.95, beta1=0.9, beta2=0.98, eps=1e-20, max_grad_norm=1.0):
        self.m, self.b1, self.b2, self.eps, self.mgn = momentum, beta1, beta2, eps, max_grad_norm
        mats = [p for blk in model.layers for n, p in blk.named_parameters() if p.requires_grad and p.ndim == 2]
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
        self.adam_params = [model.embed.weight] + [p for p in model.parameters() if p.requires_grad and p.ndim != 2]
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
        stats["gnorm_muon"] = clip_(g, self.mgn)
        torch._foreach_mul_(self.buf, self.m)
        torch._foreach_add_(self.buf, g)
        upd = torch._foreach_add(g, torch._foreach_mul(self.buf, self.m))   # nesterov: m * buf + g
        for key, idx in self.groups.items():
            ps = [self.muon[i] for i in idx]
            tr = [p.shape[0] > p.shape[1] for p in ps]
            U = torch.stack([upd[i].mT if t else upd[i] for i, t in zip(idx, tr)])
            P = torch.stack([p.mT if t else p for p, t in zip(ps, tr)])
            newP = norm_preserving(P, newton_schulz(U), lr)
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
        stats["gnorm_adam"] = clip_([p.grad for p in self.adam_params], self.mgn)
        for grp in self.adam.param_groups:
            grp["lr"] = adam_lr
        self.adam.step()
        return stats


def lr_factor(t, total, decay=0.8):
    """Levanter linear schedule, warmup 0, decay = int(0.8 * total) steps at the end, min_lr_ratio 0."""
    decay_steps = int(decay * total)
    stable = total - decay_steps
    if t < stable:
        return 1.0
    return max(0.0, 1.0 - (t - stable) / decay_steps)


class Step:
    """Stock overlap: launch head reduction during CE; reduce active grads as produced."""
    def __init__(self, model, w_mask, device):
        self.model, self.mask, self.device = model, w_mask, device
        self.opt = MuonH(model)
        self.gW = torch.empty_like(model.lm_head.weight)
        self.works = {k: [] for k in ('muon', 'head', 'adam')}
        for group, params in [('muon', self.opt.muon), ('adam', self.opt.adam_params)]:
            for p in params:
                p.register_post_accumulate_grad_hook(lambda p, g=group: self.reduce_grad(p, g))

    def reduce(self, tensor, group):
        op = dist.ReduceOp.AVG if self.device.type == 'cuda' else dist.ReduceOp.SUM
        self.works[group].append((dist.all_reduce(tensor, op=op, async_op=True), tensor))

    def reduce_grad(self, p, group):
        if p is self.model.embed.weight:
            self.rows = p.grad.index_select(0, self.idx)
            self.reduce(self.rows, group)
        else:
            self.reduce(p.grad, group)

    def wait(self, group):
        for work, tensor in self.works[group]:
            work.wait()
            if self.device.type != 'cuda':
                tensor.div_(dist.get_world_size())
        self.works[group].clear()
        if group == 'adam':
            self.model.embed.weight.grad.index_copy_(0, self.idx, self.rows)
            self.rows = None

    def __call__(self, cpu_batch, mx, f):
        ids, cu, self.idx = (v.to(self.device, non_blocking=True) for v in cpu_batch)
        h = self.model.hidden(ids, cu, mx)
        loss = inkling_inplace_ce.InplaceChunkedCE.apply(
            h, self.model.lm_head.weight, torch.roll(ids, -1), self.mask, 8192, self.gW)
        self.reduce(self.gW, 'head')
        loss.backward()
        self.model.lm_head.weight.grad = self.gW
        norms = self.opt.step(.01 * f, .004 * f, self.wait)
        self.model.zero_grad(set_to_none=True)
        return loss.detach(), norms


def root_action(device, description, fn):
    """Rank-zero-only IO/diagnostics must not strand peers in the next collective."""
    ok = torch.zeros((), dtype=torch.int32, device=device)  # fail closed on exception
    error = None
    if dist.get_rank() == 0:
        try:
            fn()
            ok.fill_(1)
        except BaseException as e:
            error = e
            try:
                traceback.print_exc()
            except Exception:
                pass  # even a broken stderr must not skip the fallback broadcast
    dist.broadcast(ok, src=0)
    if not ok.item():
        raise RuntimeError('rank zero failed: ' + description) from error


def write_json(path, obj):
    with path.open('w') as fh:
        json.dump(obj, fh, indent=1, allow_nan=False)


def main():
    a = parse()
    cuda = not a.smoke_cpu
    if cuda:
        device = torch.device('cuda', int(os.environ['LOCAL_RANK']))
        torch.cuda.set_device(device)
        assert torch.cuda.get_device_capability(device) == (9, 0), 'official target is Hopper SM90'
        torch.backends.cuda.matmul.allow_tf32 = True
    else:
        device = torch.device('cpu')
    dist.init_process_group('nccl' if cuda else 'gloo', device_id=device if cuda else None,
                            timeout=datetime.timedelta(minutes=12))
    try:
        run(a, device)
    finally:
        dist.destroy_process_group()


def run(a, device):
    cuda = device.type == 'cuda'
    rank, world = dist.get_rank(), dist.get_world_size()
    cfg = dict(M.CONFIG, loop_num_passes=1, checkpoint_loop=bool(a.checkpoint_loop))
    if cuda:
        assert world == 8 and cfg['seq_len'] == 32768
        B = 8
    else:
        cfg.update(hidden=32, inter=64, heads=2, kv_heads=1, head_dim=16, d_rel=8,
                   rel_extent=16, sliding_window_size=8, layers=6, loop_end=6, seq_len=16)
        B = world
    T = cfg['seq_len']
    # The official clock init does file IO only on rank zero and has no collectives.
    root_action(device, 'output and clock init', lambda: clock.init(str(a.out)))
    if rank != 0:
        clock.init(str(a.out))
    stages = build_arms(a.candidate, cuda)
    if cuda:
        global _adamh_c
        _adamh_c = torch.compile(_adamh)
    w_mask = torch.ones(B // world, T, device=device)
    w_mask[:, -1] = 0
    steps = {}
    for arm in ('A', 'B'):
        model = M.Inkling2Mini(cfg).to(device)
        model.init_weights(a.seed)
        freeze_unused(model)
        steps[arm] = Step(model, w_mask.flatten(), device)
    loader = Windows(a.data, T, B, a.seed)
    rows = []
    def log(rec):
        print(json.dumps(rec, allow_nan=False), flush=True)
        with (a.out / 'abba.jsonl').open('a') as fh:
            fh.write(json.dumps(rec, allow_nan=False) + '\n')
    root_action(device, 'run header', lambda: log(dict(event='setup', candidate=a.candidate,
                cpu_smoke=not cuda, shape=[world, B, T, cfg['hidden']], checkpoint_loop=cfg['checkpoint_loop'],
                seed=a.seed, warmup_pairs=a.warmup_pairs, timed_pairs=a.timed_pairs)))
    for pair in range(a.warmup_pairs + a.timed_pairs):
        cpu_batch, mx, windows = loader.batch(pair, rank, world, cuda)
        order = 'AB' if pair % 2 == 0 else 'BA'
        f = lr_factor(pair, 4959)  # stock step schedule, not dependent on arm speed
        for arm in order:
            activate(stages[arm])
            if cuda:
                torch.cuda.reset_peak_memory_stats(device)
            dist.barrier()
            before = clock.total()
            clock.start()
            t0 = time.perf_counter()
            loss, norms = steps[arm](cpu_batch, mx, f)
            if cuda:
                torch.cuda.synchronize(device)
            dt = time.perf_counter() - t0  # local, before the official stop broadcast
            # clock.stop synchronizes CUDA and broadcasts go from rank 0 before
            # rank 0 appends clock.jsonl. Catch an IO failure AFTER its collective.
            clock_error = None
            try:
                go = clock.stop()
            except OSError as e:
                go, clock_error = False, e
            def check_clock():
                if clock_error is not None:
                    raise clock_error
                if not go:
                    raise RuntimeError('budget spent before full matched diagnostic')
            root_action(device, 'clock stop', check_clock)
            peak = torch.cuda.max_memory_allocated(device) if cuda else 0
            maxima = torch.tensor([dt, peak], dtype=torch.float64, device=device)
            dist.all_reduce(maxima, op=dist.ReduceOp.MAX)
            dist.all_reduce(loss, op=dist.ReduceOp.SUM)
            def record():
                rec = dict(pair=pair, arm=arm, candidate=a.candidate, warmup=pair<a.warmup_pairs,
                           lr_factor=f, windows=windows, loss=loss.item()/world, max_rank_step_s=maxima[0].item(),
                           clock_rank0_step_s=clock.total()-before, max_rank_peak_bytes=int(maxima[1].item()),
                           **{k:v.item() for k,v in norms.items()})
                rows.append(rec)
                log(rec)
                if arm == 'A':
                    NC.log_train_point(str(a.out), pair+1, rec['loss'], train_seconds=clock.total())
            root_action(device, 'step diagnostics', record)

    def finish():
        by_arm = {k:[r for r in rows if r['arm']==k and not r['warmup']] for k in ('A', 'B')}
        ar, br = by_arm['A'], by_arm['B']
        def metric(records, k):
            return np.array([r[k] for r in records])
        ta, tb = (metric(rs, 'max_rank_step_s') for rs in (ar, br))
        summ = dict(candidate=a.candidate, cpu_smoke=not cuda, scored_arm='A', pairs=len(ar),
                    ref_median_s=float(np.median(ta)), candidate_median_s=float(np.median(tb)),
                    paired_median_ref_over_candidate=float(np.median(ta/tb)),
                    ref_tok_s=B*T/float(np.median(ta)), candidate_tok_s=B*T/float(np.median(tb)),
                    peak_bytes={k:max(r['max_rank_peak_bytes'] for r in rs) for k,rs in by_arm.items()},
                    max_paired_abs_delta={k:float(np.max(np.abs(metric(ar,k)-metric(br,k))))
                                          for k in ('loss','gnorm_muon','gnorm_head','gnorm_adam')})
        torch.save({k:v.cpu() for k,v in steps['A'].model.state_dict().items()}, a.out / 'model.pt')
        write_json(a.out / 'config.json', {'model': cfg})
        shutil.copyfile(NC.data_tokenizer(a.data), a.out / 'tokenizer.json')
        write_json(a.out / 'abba.json', {'summary': summ, 'samples': rows})
        print('ABBA_SUMMARY', json.dumps(summ, allow_nan=False), flush=True)
    root_action(device, 'save checkpoint and ABBA summary', finish)


if __name__ == '__main__':
    main()
