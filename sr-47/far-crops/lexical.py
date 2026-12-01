"""Training-only reparameterization of the input dictionary; fold before saving."""
import re
import torch


def links(pieces):
    ids = {p: i for i, p in enumerate(pieces) if p}
    edges = []
    for i, p in enumerate(pieces):
        if not p or p.startswith(b'<|') and p.endswith(b'|>'):
            continue
        # Canonical whitespace/case/escaping: share only when the canonical
        # sequence occurs as an entire native token in the fitted vocabulary.
        stripped = p.lstrip(b' \t') or p
        core = stripped.lower()
        cores = [core, stripped]
        if b'\\' in p:
            cores.insert(0, re.sub(rb'\\([ntr"\\])', lambda m: {
                b'n': b'\n', b't': b'\t', b'r': b'\r', b'"': b'"', b'\\': b'\\'
            }[m[1]], p))
        row = {}
        for canonical in cores:
            j = ids.get(canonical)
            if j is not None and j != i:
                row[j] = 0.55
                break
        # Share substantial spelling fragments. Among proper splits prefer
        # balanced constituents, then earlier ranks, without any corpus counts.
        best = None
        if core.isalpha() and 4 <= len(core) <= 64:
            for k in range(2, len(core)-1):
                a, b = ids.get(core[:k]), ids.get(core[k:])
                if a is not None and b is not None:
                    key = (max(a, b) * (1 + abs(len(core)-2*k)/len(core)), k, a, b)
                    if best is None or key < best:
                        best = key
        if best is not None:
            _, k, a, b = best
            for j, n in ((a, k), (b, len(core)-k)):
                row[j] = row.get(j, 0.0) + 0.4 * n / len(core)
        edges.extend((i, j, coeff) for j, coeff in row.items())
    return edges


class FamilyMap(torch.autograd.Function):
    @staticmethod
    def forward(ctx, weight, a, at):
        ctx.at = at
        return torch.sparse.addmm(weight, a, weight)

    @staticmethod
    def backward(ctx, grad):
        g = grad.contiguous()
        return torch.sparse.addmm(g, ctx.at, g), None, None


def install(model, pieces):
    w = model.embed.weight
    edges = links(pieces)
    if not edges:
        return
    i, j, coeff = zip(*edges)
    a = torch.sparse_coo_tensor(torch.tensor([i, j]), torch.tensor(coeff, dtype=w.dtype),
                                (len(pieces), len(pieces))).coalesce()
    model.family_a = a.to_sparse_csr().to(w.device)
    model.family_at = a.transpose(0, 1).coalesce().to_sparse_csr().to(w.device)


def effective(model):
    w = model.embed.weight
    if getattr(model, 'family_a', None) is None:
        return w
    return FamilyMap.apply(w, model.family_a, model.family_at)


@torch.no_grad()
def fold(model):
    model.embed.weight.copy_(effective(model))
    model.family_a = model.family_at = None
