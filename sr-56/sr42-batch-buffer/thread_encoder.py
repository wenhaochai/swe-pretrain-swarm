"""Fused preprocessing only: preserve CopyTikTok.encode's special tokens and repair fallback."""
def encode_array(tok, text):
    encode = getattr(tok._enc, 'encode_to_numpy', None)
    if encode is not None:
        try:
            return encode(text, allowed_special='all')
        except UnicodeEncodeError:
            pass
    return tok.encode(text)


def encode_array_batch(tok,texts,num_threads):
    from concurrent.futures import ThreadPoolExecutor
    from functools import partial
    with ThreadPoolExecutor(max_workers=max(1,int(num_threads))) as pool:
        return list(pool.map(partial(encode_array,tok),texts))
