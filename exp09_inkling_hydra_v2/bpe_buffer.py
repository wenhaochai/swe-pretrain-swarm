"""Bind an encoder for a training worker; the output is only consumed as a sequence of IDs."""
import numpy as np


def worker_encoder(codec):
    core = getattr(codec, '_enc', None)
    encode = getattr(core, 'encode_to_numpy', None)
    if encode is None:
        return codec.encode
    has_sys = bool(getattr(codec, 'system_bodies', None))

    def encode_ids(text):
        # encode_to_numpy does not implement Encoding.encode's unpaired-surrogate fallback.
        try:
            if has_sys:
                prefix, rest = codec._split_system(text)
                if prefix:
                    tail = encode(rest, allowed_special='all')
                    return np.concatenate((np.asarray(prefix, dtype=tail.dtype), tail))
            return encode(text, allowed_special='all')
        except UnicodeEncodeError:
            return codec.encode(text)

    return encode_ids
