"""Pack a system-body codec's prefix and native BPE tail into a worker shard row."""
import numpy as np


def row_encoder(codec):
    native = getattr(codec._enc, 'encode_to_numpy', None)
    bos, eos = int(codec.bos_id), int(codec.eos_id)

    def row(text, hb, he):
        if native is None:
            prefix, tail = (), codec.encode(text)
        else:
            prefix, rest = codec._split_system(text)
            try:
                tail = native(rest, allowed_special='all')
            except UnicodeEncodeError:
                prefix, tail = (), codec.encode(text)
        n = int(hb) + len(prefix) + len(tail) + int(he)
        out = np.empty(n, dtype=np.uint16)
        if hb:
            out[0] = bos
        split = int(hb) + len(prefix)
        out[int(hb):split] = prefix
        out[split:split + len(tail)] = tail
        if he:
            out[-1] = eos
        return out

    return row
