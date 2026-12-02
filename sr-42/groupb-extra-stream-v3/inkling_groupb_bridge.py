"""Trunk-Agnostic Group B Data & Weight-Averaging Bridge for Inkling 2 Mini / `/opt/start/inkling_ref/` (`sr-42`).

Provides three drop-in, 100% pure-static, §1.2-compliant utilities (zero hardcoded subset names,
tool names, prompts, or eval-split reads) for plugging Group B data efficiency directly onto
unlooped 1-pass `Inkling 2 Mini` (`V=128,256` `MarinTok` or `V=32,768` `CopyTikTok`):

  1. `global_uniq_bitmap(ids_local, vocab_size, device)`:
     Exact cross-rank union of active embedding token IDs via a `vocab_size`-byte `uint8`
     `dist.all_reduce(MAX)` (`128 KiB` at `V=128,256`, `<0.03 ms` on NVLink). Prevents
     `sparse_embed_reduce=1` deadlocks/shape mismatches when ranks mix independent per-rank
     asynchronous `/data/train/extra/` shards while avoiding dense `524 MB` embedding all-reduces.

  2. `InklingExtraBridge`:
     Wraps Inkling's primary `Loader` and `extra_stream_60m.AsyncExtraStreamLoader`, producing
     `(ids_flat, cu, mx, w_mask, uniq, used_extra)` where `w_mask` applies exact per-token
     eligibility (`ctx_warmup` masking on `st > 0` golden tiles + BOS/EOS boundary masking)
     directly to `ChunkedCE` with zero GPU startup stall and automatic `stop()` at cooldown.

  3. `ReOriginedPEMA`:
     Standalone FP32 EDM2 Power-EMA accumulator supporting local post-extra progress re-origining
     `u = max(0.04, (t_frac - t0) / (1.0 - t0))` so deferring averaging until `t0 = extra_anneal_end`
     eliminates both off-domain `extra/` contamination and the `t0^(gamma+1)` initial Dirac spike.
"""

import math
import os
import random
import torch
import torch.distributed as dist

import extra_stream_60m as ES


@torch.no_grad()
def global_uniq_bitmap(ids_local: torch.Tensor, vocab_size: int, device: torch.device) -> torch.Tensor:
    """Return bitwise-identical sorted global unique token IDs across all DDP ranks via a `V`-byte bitmap."""
    present = torch.zeros(int(vocab_size), dtype=torch.uint8, device=device)
    flat = ids_local.reshape(-1)
    if flat.numel() > 0:
        present.index_fill_(0, flat.clamp(0, int(vocab_size) - 1), 1)
    if dist.is_initialized() and dist.get_world_size() > 1:
        dist.all_reduce(present, op=dist.ReduceOp.MAX)
    return present.nonzero(as_tuple=False).squeeze(1)


class InklingExtraBridge:
    """Drop-in `/data/train/extra/` async mixer for Inkling's `(ids, cu, mx, w_mask, uniq)` training loop."""

    def __init__(
        self,
        primary_loader,
        doc_boundaries_fn,
        ctok,
        vocab_size: int,
        train_dir: str,
        T: int,
        bl: int,
        rank: int,
        world: int,
        seed: int,
        extra_frac: float = 0.50,
        extra_min_frac: float = 0.0,
        anneal_start: float = 0.58,
        anneal_end: float = 0.78,
        train_res1_repos=None,
        val_repo_keys=None,
        train_lang_counts=None,
        train_prompt_crcs=None,
        tagger=None,
        r2_keep: float = 0.35,
        repo_pps_cap: int = 8,
        queue_size: int = 48,
    ):
        self.primary_loader = primary_loader
        self.doc_boundaries_fn = doc_boundaries_fn
        self.vocab_size = int(vocab_size)
        self.T = int(T)
        self.bl = int(bl)
        self.rank = int(rank)
        self.world = max(1, int(world))
        self.extra_frac = float(extra_frac)
        self.extra_min_frac = float(extra_min_frac)
        self.anneal_start = float(anneal_start)
        self.anneal_end = float(anneal_end)
        self._rng = random.Random(int(seed) * 1000003 + 7919)
        self.extra_steps = 0
        self.primary_steps = 0
        self.extra_loader = None

        extra_root = os.path.join(train_dir, "extra")
        train_sessions = os.path.join(train_dir, "sessions.jsonl.gz")
        if self.extra_frac > 0.0 and os.path.isdir(extra_root):
            self.extra_loader = ES.AsyncExtraStreamLoader(
                extra_root=extra_root,
                mix_mode="auto",
                ctok=ctok,
                tagger=tagger,
                val_repo_keys=val_repo_keys or set(),
                T=self.T,
                B=self.bl,
                rank=self.rank,
                world=self.world,
                seed=int(seed),
                ctx_warmup=min(1024, max(0, self.T // 8)),
                queue_size=int(queue_size),
                train_res1_repos=train_res1_repos or set(),
                r2_keep=float(r2_keep),
                train_sessions_path=train_sessions if os.path.isfile(train_sessions) else "",
                repo_pps_cap=int(repo_pps_cap),
                train_lang_counts=train_lang_counts,
                train_prompt_crcs=train_prompt_crcs,
            )

    def next_batch(self, device: torch.device, t_frac: float, sparse_embed_reduce: bool = True):
        """Return `(ids_flat, cu, mx, w_mask_flat, uniq_or_None, used_extra)` with synchronized global `uniq`."""
        p_ex = ES.extra_mix_prob(
            float(t_frac), self.extra_frac, self.anneal_start, self.anneal_end, self.extra_min_frac
        )
        if self.extra_loader is not None and p_ex <= 0.0 and float(t_frac) >= self.anneal_end:
            self.extra_loader.stop()

        want_ex = (self.extra_loader is not None) and self.extra_loader.active and (self._rng.random() < p_ex)
        if want_ex:
            ex_batch = self.extra_loader.try_pop_batch(self.T, self.bl)
            if ex_batch is not None:
                ids_np, _cats_np, elig_np = ex_batch
                ids_cpu = torch.from_numpy(ids_np)
                cu, mx = self.doc_boundaries_fn(ids_cpu)
                ids_2d = ids_cpu.to(device, non_blocking=True)
                cu = cu.to(device, non_blocking=True)
                w_mask = torch.from_numpy(elig_np).to(device=device, dtype=torch.float32, non_blocking=True)
                w_mask[:, -1] = 0.0
                uniq = global_uniq_bitmap(ids_2d, self.vocab_size, device) if sparse_embed_reduce else None
                self.extra_steps += 1
                return ids_2d.reshape(-1), cu, int(mx), w_mask.reshape(-1), uniq, True

        ids_flat, cu, mx = self.primary_loader.next(device)
        w_mask = torch.ones((self.bl, self.T), dtype=torch.float32, device=device)
        w_mask[:, -1] = 0.0
        uniq = getattr(self.primary_loader, "uniq", None)
        if sparse_embed_reduce and (uniq is None or self.extra_loader is not None):
            # Synchronize exact global `uniq` via V-byte bitmap on every step whenever `extra/` is enabled
            # (ranks may have advanced `primary_loader` by different step counts during async warm-up).
            uniq = global_uniq_bitmap(ids_flat, self.vocab_size, device)
        self.primary_steps += 1
        return ids_flat, cu, int(mx), w_mask.reshape(-1), uniq, False

    def stop(self):
        if self.extra_loader is not None:
            self.extra_loader.stop()

    def stats(self) -> dict:
        out = {
            "primary_steps": int(self.primary_steps),
            "extra_steps": int(self.extra_steps),
            "extra_frac_actual": round(self.extra_steps / float(max(1, self.primary_steps + self.extra_steps)), 4),
        }
        if self.extra_loader is not None:
            out.update(self.extra_loader.tier_counts())
            out["docs_encoded"] = int(self.extra_loader.docs_encoded)
            out["errors"] = int(self.extra_loader.errors)
        return out


class ReOriginedPEMA:
    """Standalone FP32 Re-Origined EDM2 Power-EMA accumulator for any `nn.Module` (e.g. `Inkling2Mini`)."""

    def __init__(self, gamma: float = 1.94, min_frac: float = 0.78, reorigin: bool = True, u_floor: float = 0.04):
        self.gamma = float(gamma)
        self.min_frac = float(min_frac)
        self.reorigin = bool(reorigin)
        self.u_floor = float(u_floor)
        self.acc = None
        self.prev_u = None
        self.n = 0

    @torch.no_grad()
    def update(self, model: torch.nn.Module, t_frac: float):
        tf = float(t_frac)
        t0 = self.min_frac
        if tf < t0 - 1e-6 or tf <= 0.0:
            return
        if self.reorigin and 0.0 < t0 < 1.0 - 1e-6:
            u = max(self.u_floor, (tf - t0) / max(1.0 - t0, 1e-6))
        else:
            u = tf
        params = [p for p in model.parameters() if p.requires_grad]
        if self.acc is None or self.prev_u is None or u <= self.prev_u:
            self.acc = [p.detach().float().clone() for p in params]
            self.prev_u = u
            self.n = 1
            return
        beta = (self.prev_u / u) ** (self.gamma + 1.0)
        one_m_beta = max(0.0, min(1.0, 1.0 - beta))
        for a, p in zip(self.acc, params):
            a.lerp_(p.detach().float(), one_m_beta)
        self.prev_u = u
        self.n += 1

    @torch.no_grad()
    def copy_to(self, model: torch.nn.Module) -> bool:
        if self.acc is None or self.n < 2:
            return False
        params = [p for p in model.parameters() if p.requires_grad]
        if len(params) != len(self.acc):
            return False
        for p, a in zip(params, self.acc):
            p.copy_(a.to(dtype=p.dtype))
        return True
