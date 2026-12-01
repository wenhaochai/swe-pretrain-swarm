"""Orientation metadata for MuonH with fixed parameter identity and storage."""

def orientation_plan(matrices, groups):
    plan = []
    for indices in groups.values():
        params = tuple(matrices[i] for i in indices)
        transposed = tuple(p.shape[0] > p.shape[1] for p in params)
        oriented = tuple(p.detach().mT if tr else p.detach() for p, tr in zip(params, transposed))
        plan.append((tuple(indices), params, transposed, oriented))
    return tuple(plan)
