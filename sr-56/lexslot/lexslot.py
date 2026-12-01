"""Window-local lexical symbols. The public text codec never emits a slot."""
import numpy as np
import torch

NSLOTS = 1024


def eligible_ids(tok):
    # Common closed-class words already have well estimated output rows. Share
    # the rest by order of first mention; no counts fitted outside the run.
    lut = np.zeros(tok.vocab_size, dtype=bool)
    for i, piece in enumerate(tok.pb):
        word = piece.lstrip(b' ')
        if i >= 1536 and word and word.isascii() and word.replace(b'_', b'a').isalnum() and not word.isdigit():
            lut[i] = True
    return lut


def bind(ids, boundaries, eligible, vocab, *, tables=False):
    """Slot on each input; target slot only if it was bound before the target.

    np.unique gets first appearances, but a token's ID depends only on its
    own first occurrence and the count of earlier distinct lexemes. Future
    events cannot change slot names. Windows and packed documents reset.
    """
    x = np.asarray(ids).reshape(-1)
    offset = vocab - NSLOTS
    input_slots = np.full(len(x), -1, dtype=np.int64)
    targets = np.full(len(x), -1, dtype=np.int64)
    documents = []
    for a, b in zip(boundaries[:-1], boundaries[1:]):
        a, b = int(a), int(b)
        pos = np.flatnonzero(eligible[x[a:b]]) + a
        if len(pos):
            literals, first, inv = np.unique(x[pos], return_index=True, return_inverse=True)
            order = np.argsort(first)
            keep = order[:NSLOTS]
            alias = np.full(len(order), -1, dtype=np.int64)
            alias[keep] = np.arange(len(keep)) + offset
            slots = alias[inv]
            input_slots[pos] = slots
            repeated = pos > pos[first[inv]]
            targets[pos[repeated] - 1] = slots[repeated]
            if tables:
                documents.append((a, b, literals[keep], pos[first[keep]]))
        elif tables:
            documents.append((a, b, np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)))
    return input_slots, targets, documents


def fold(logits, tables):
    # Within a document, physical slots are unique and never reassigned. Fold
    # into the literal only on and after its first observation (next-token row).
    v = logits.shape[-1] - NSLOTS
    for a, b, literals, births in tables:
        if not len(literals):
            continue
        lit = torch.as_tensor(literals, device=logits.device, dtype=torch.long)
        born = torch.as_tensor(births, device=logits.device, dtype=torch.long)
        for s in range(a, b, 1024):
            e = min(s + 1024, b)
            rows = logits[s:e]
            slot = rows[:, v:v + len(lit)].masked_fill(torch.arange(s, e, device=logits.device)[:, None] < born, -torch.inf)
            rows.index_copy_(1, lit, torch.logaddexp(rows.index_select(1, lit), slot))
    return logits[:, :v].contiguous()
