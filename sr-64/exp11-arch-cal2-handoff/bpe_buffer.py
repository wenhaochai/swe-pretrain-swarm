"""Bind an encoder for a training worker; the output is only consumed as a sequence of IDs."""
import numpy as np


def worker_encoder(codec):
    core = getattr(codec, '_enc', None)
    encode = getattr(core, 'encode_to_numpy', None)
    if encode is None:
        return codec.encode
    has_sys = bool(getattr(codec, 'system_bodies', None))
    split_sys = getattr(codec, '_split_system', None) if has_sys else None

    def encode_ids(text):
        # encode_to_numpy does not implement Encoding.encode's unpaired-surrogate fallback.
        try:
            if split_sys is not None:
                pref, rest = split_sys(text)
                tail = encode(rest, allowed_special='all')
                if pref:
                    return np.concatenate((np.asarray(pref, dtype=tail.dtype), tail))
                return tail
            return encode(text, allowed_special='all')
        except UnicodeEncodeError:
            return codec.encode(text)

    return encode_ids
