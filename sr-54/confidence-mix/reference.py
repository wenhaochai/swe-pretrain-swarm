"""CPU reference for a causal mixture of confidence levels on tool-call rows."""
import torch


@torch.no_grad()
def calibrate(rows, ids, pos, scales=(0.85, 1., 1.15), prior=(0.125, 0.75, 0.125)):
    # rows[i] predicts ids[pos[i]+1]. pos is sorted, unique, prefix-selected.
    # Each call has a fresh prior; count the realized token only *after* emitting.
    if not len(pos):
        return rows.clone()
    logw = rows.new_tensor(prior).log()
    output = []
    for i, (row, t) in enumerate(zip(rows, pos)):
        lp = torch.stack([(row * s).log_softmax(0) for s in scales])
        output.append(torch.logsumexp(logw[:, None] + lp, 0))
        if i + 1 < len(pos):
            logw = (logw + lp[:, ids[t+1]]).log_softmax(0)
    return torch.stack(output)
