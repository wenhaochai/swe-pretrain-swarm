"""Write row-local next-token targets into an exclusively owned StageLoader slot."""
import numpy as np


def fill_targets(ids, cats, eligible, eos, tgt, cat, valid):
    tgt = tgt.reshape(ids.shape)
    cat = cat.reshape(ids.shape)
    valid = valid.reshape(ids.shape)
    tgt[:, :-1] = ids[:, 1:]
    cat[:, :-1] = cats[:, 1:]
    # Preserve the reference roll even in the masked final column.
    tgt[:, -1] = ids[:, 0]
    cat[:, -1] = cats[:, 0]
    keep = ids != eos
    np.logical_and(keep[:, :-1], keep[:, 1:], out=valid[:, :-1])
    valid[:, :-1] &= eligible[:, 1:]
    valid[:, -1] = False
