"""Native uint32 buffer batch retokenization (`encode_to_numpy`) preserving `system_bodies` and UTF-8 fallback."""
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import numpy as np


def encode_array(tok, text: str):
    prefix = None
    if getattr(tok, "system_bodies", None):
        p, rest = tok._split_system(text)
        if p:
            prefix = p
            text = rest
    encode = getattr(tok._enc, "encode_to_numpy", None)
    if encode is not None:
        try:
            arr = encode(text, allowed_special="all")
            if prefix is not None:
                out = np.empty(len(prefix) + len(arr), dtype=arr.dtype)
                out[:len(prefix)] = prefix
                out[len(prefix):] = arr
                return out
            return arr
        except UnicodeEncodeError:
            pass
    if prefix is not None:
        return prefix + tok._enc.encode(text, allowed_special="all")
    return tok.encode(text)


def encode_array_batch(tok, texts: list, num_threads: int):
    if not texts:
        return []
    with ThreadPoolExecutor(max_workers=max(1, int(num_threads))) as pool:
        return list(pool.map(partial(encode_array, tok), texts))
