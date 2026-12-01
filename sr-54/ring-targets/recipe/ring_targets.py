"""Fill disjoint flat ring-slot outputs for a batch of B x T tokens (T >= 1)."""


def fill_targets(ids, cats, eligible, eos, tgt_out, cat_out, valid_out):
    tgt = tgt_out.reshape(ids.shape)
    cat = cat_out.reshape(ids.shape)
    valid = valid_out.reshape(ids.shape)
    tgt[:, :-1] = ids[:, 1:]
    tgt[:, -1] = ids[:, 0]
    cat[:, :-1] = cats[:, 1:]
    cat[:, -1] = cats[:, 0]
    valid[:, :-1] = eligible[:, 1:] & (ids[:, :-1] != eos) & (ids[:, 1:] != eos)
    valid[:, -1] = False
