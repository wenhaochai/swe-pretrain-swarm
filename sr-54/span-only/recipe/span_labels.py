"""Project half-open byte spans onto tokens by their last byte (sr-56/span-role-tagger)."""


def paint_spans(labels, last_byte, valid, spans, value):
    for lo, hi in spans:
        start, stop = last_byte.searchsorted((lo, hi), side='left')
        labels[start:stop] = value
    # Empty pieces share the preceding byte endpoint but never have a role.
    if spans and not valid.all():
        labels[~valid] = 4
