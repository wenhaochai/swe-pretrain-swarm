"""Bind an encoder for a training worker; the output is only consumed as a sequence of IDs."""
import numpy as np


def worker_encoder(codec):
    core = getattr(codec, "_enc", None)
    encode = getattr(core, "encode_to_numpy", None)
    if encode is None:
        return codec.encode
    split_sys = getattr(codec, "_split_system", None)
    sys_bodies = getattr(codec, "system_bodies", None)
    if not sys_bodies or split_sys is None:
        def encode_ids(text):
            # encode_to_numpy does not implement Encoding.encode's unpaired-surrogate fallback.
            try:
                return encode(text, allowed_special="all")
            except UnicodeEncodeError:
                return codec.encode(text)

        return encode_ids

    def encode_ids_sys(text):
        try:
            prefix, rest = split_sys(text)
            tail = encode(rest, allowed_special="all")
            if not prefix:
                return tail
            return np.concatenate((np.asarray(prefix, dtype=tail.dtype), tail))
        except UnicodeEncodeError:
            return codec.encode(text)

    return encode_ids_sys
