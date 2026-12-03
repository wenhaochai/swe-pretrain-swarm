"""Bind an encoder for a training worker, preserving exact SystemBodyMacro prefix compression."""
import numpy as np


def worker_encoder(codec):
    core = getattr(codec, "_enc", None)
    encode = getattr(core, "encode_to_numpy", None)
    if encode is None:
        return codec.encode
    split_sys = getattr(codec, "_split_system", None)
    has_sys = bool(getattr(codec, "system_bodies", None)) and (split_sys is not None)

    def encode_ids(text):
        try:
            if has_sys:
                prefix, rest = split_sys(text)
                arr = encode(rest, allowed_special="all")
                if prefix:
                    p_arr = np.asarray(prefix, dtype=arr.dtype)
                    return np.concatenate((p_arr, arr))
                return arr
            return encode(text, allowed_special="all")
        except UnicodeEncodeError:
            return codec.encode(text)

    return encode_ids
