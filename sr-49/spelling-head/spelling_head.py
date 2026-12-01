"""Tie part of the next-token classifier across case/space variants at train time."""
import collections

import torch
import torch.distributed as dist


class SpellingHead:
    def __init__(self, tokenizer, weight, rank, world):
        self.width = max(1, weight.shape[1] // 4)
        families = collections.defaultdict(list)
        for word, idx in tokenizer.mergeable_ranks.items():
            stem = word.removeprefix(b' ')
            if len(stem) >= 2 and stem.isalpha():
                families[stem.lower()].append(idx)
        groups = [sorted(rows) for rows in families.values() if len(rows) > 1]
        groups.sort(key=lambda rows: rows[0])
        members = [(row, rows[0], g) for g, rows in enumerate(groups) for row in rows]
        device = weight.device
        def ids(values):
            return torch.tensor(values, device=device, dtype=torch.long)
        rows = ids([row for row, _, _ in members])
        reps = ids([rep for _, rep, _ in members])
        with torch.no_grad():
            weight[:, :self.width].index_copy_(0, rows, weight[:, :self.width].index_select(0, reps))
        size = (len(weight) + world - 1) // world
        mine = [(row - rank * size, g) for row, _, g in members if rank * size <= row < (rank + 1) * size]
        self.local = ids([r for r, _ in mine])
        self.group = ids([g for _, g in mine])
        self.buf = torch.zeros(len(groups), self.width, device=device, dtype=torch.float32)
        self.world = world
        if rank == 0:
            print(f'[spelling head] {len(members)} rows in {len(groups)} families; {self.width} shared dimensions', flush=True)

    @torch.no_grad()
    def project_gradient(self, grad_shard):
        if not self.buf.numel():
            return
        # The CE kernel has already reduced data-parallel gradients and split vocab rows.
        # Sum across the spelling family, then put the same derivative at each replica.
        grad = grad_shard[:, :self.width]
        self.buf.zero_().index_add_(0, self.group, grad.index_select(0, self.local))
        if self.world > 1:
            dist.all_reduce(self.buf)
        grad.index_copy_(0, self.local, self.buf.index_select(0, self.group))
