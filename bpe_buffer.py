"""Bind an encoder for a training worker; the output is only consumed as a sequence of IDs."""
import numpy as np


def worker_encoder(codec):
    core = getattr(codec, '_enc', None)
    encode = getattr(core, 'encode_to_numpy', None)
    if encode is None:
        return codec.encode
    split_sys = getattr(codec, '_split_system', None)
    has_sys = bool(getattr(codec, 'system_bodies', None)) and split_sys is not None

    def encode_ids(text):
        # encode_to_numpy does not implement Encoding.encode's unpaired-surrogate fallback.
        try:
            if has_sys:
                prefix, rest = split_sys(text)
                if prefix:
                    tail = encode(rest, allowed_special='all')
                    out = np.empty(len(prefix) + len(tail), dtype=np.uint32)
                    out[:len(prefix)] = prefix
                    out[len(prefix):] = tail
                    return out
            return encode(text, allowed_special='all')
        except UnicodeEncodeError:
            return codec.encode(text)

    return encode_ids
