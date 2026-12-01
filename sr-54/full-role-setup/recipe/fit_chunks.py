"""Ordered input to the copy-tokenizer BPE trainer."""


def iter_fit_chunks(texts, specials, tc_spans):
    """Clean one document at a time, then emit the preselected spans verbatim."""
    for text in texts:
        for special in specials:
            if special in text:
                text = text.replace(special, "\n")
        for start in range(0, len(text), 4096):
            yield text[start:start + 4096]
    yield from tc_spans
