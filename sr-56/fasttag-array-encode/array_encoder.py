"""Fused preprocessing only: preserve CopyTikTok.encode's special tokens and repair fallback."""
def encode_array(tok, text):
    encode = getattr(tok._enc, 'encode_to_numpy', None)
    if encode is not None:
        try:
            return encode(text, allowed_special='all')
        except UnicodeEncodeError:
            pass
    return tok.encode(text)
