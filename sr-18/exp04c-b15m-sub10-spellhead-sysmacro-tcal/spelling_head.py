"""Bilateral output morphological stem tying (`SpellingHead`) across ASCII case/leading-space variants.

Ties the first `width` (`hidden // 4` by default) columns of `lm_head.weight` across BPE tokens sharing
an ASCII alphabetic stem (`len(stem) >= 2`, `stem.isalpha()`), summing their sharded vocabulary gradients
across ranks before the `ShardedSplitMuonH` `lm_head` AdamH step. Zero inference or `model.py` overhead.
"""
import collections
import torch
import torch.distributed as dist


class SpellingHead:
    def __init__(self, tokenizer, weight: torch.Tensor, rank: int, world: int, width: int = 0):
        self.width = int(width) if int(width) > 0 else max(1, weight.shape[1] // 4)
        families = collections.defaultdict(list)
        for word, idx in tokenizer.mergeable_ranks.items():
            stem = word.removeprefix(b" ")
            if len(stem) >= 2 and stem.isalpha() and int(idx) < len(weight):
                families[stem.lower()].append(int(idx))
        groups = [sorted(rows) for rows in families.values() if len(rows) > 1]
        groups.sort(key=lambda rows: rows[0])
        members = [(row, rows[0], g) for g, rows in enumerate(groups) for row in rows]
        device = weight.device

        def ids(values):
            return torch.tensor(values, device=device, dtype=torch.long)

        rows = ids([row for row, _, _ in members])
        reps = ids([rep for _, rep, _ in members])
        if rows.numel() > 0:
            with torch.no_grad():
                weight[:, :self.width].index_copy_(0, rows, weight[:, :self.width].index_select(0, reps))

        size = (len(weight) + world - 1) // world if world > 1 else len(weight)
        r_lo = rank * size if world > 1 else 0
        r_hi = min(len(weight), r_lo + size) if world > 1 else len(weight)
        mine = [(row - r_lo, g) for row, _, g in members if r_lo <= row < r_hi]
        self.local = ids([r for r, _ in mine])
        self.group = ids([g for _, g in mine])
        self.buf = torch.zeros((len(groups), self.width), device=device, dtype=torch.float32)
        self.world = int(world)
        self.stats = {
            "enabled": True,
            "n_rows": len(members),
            "n_families": len(groups),
            "width": int(self.width),
        }
        if rank == 0:
            print(
                f"[spelling-head] {len(members)} rows in {len(groups)} families; width={self.width}",
                flush=True,
            )

    @torch.no_grad()
    def project_gradient(self, grad_shard: torch.Tensor):
        if self.buf.numel() == 0:
            return
        grad = grad_shard[:, :self.width]
        self.buf.zero_()
        if self.local.numel() > 0:
            self.buf.index_add_(0, self.group, grad.index_select(0, self.local).float())
        if dist.is_initialized() and self.world > 1:
            dist.all_reduce(self.buf, op=dist.ReduceOp.SUM)
        if self.local.numel() > 0:
            grad.index_copy_(0, self.local, self.buf.index_select(0, self.group).to(dtype=grad.dtype))
