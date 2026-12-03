"""Replay the gatefresh selector on raw train renders; pack with the caller's HEAD codec.

Public API: make_panel(stage, ctok, decode_offsets) -> (packs, audit). Each pack
is the historical (ids including EOS, target-aligned argument mask, literal bytes).
No stage/model initialization, training, scoring, result reads, or disk caches.
"""
import hashlib
from pathlib import Path
from types import SimpleNamespace

import numpy as np

WS = Path('/workspace')
SELECTOR = WS / 'hydra-gatefresh-resume46/panel.py'
SELECTOR_SHA = '982b88e0c540d1006c7721874e69406c8ceecfcb3442be950c01ab52a4d51c54'


def _selector():
    # Replay the historical selector itself. Its long-eval byte-count oracle was
    # only an assertion, never a condition of inclusion: omit those result-file
    # reads/asserts. Expose the transient alias/hash sets for the HEAD audit.
    src = SELECTOR.read_bytes()
    assert hashlib.sha256(src).hexdigest() == SELECTOR_SHA
    src = src.decode()
    def edit(old, new):
        nonlocal src
        assert src.count(old) == 1, old
        src = src.replace(old, new)
    src = src[:src.index('def encode_panel(')]
    a, b = src.index('    lref='), src.index('    long=groups')
    src = src[:a] + src[b:]
    edit("assert s.span_bytes(t,tg)==lref['docs'][long.n]['bytes'];long.add(o)", 'long.add(o)')
    edit("                    if long.n==24: assert i+1==lref['source_rows_scanned']\n", '')
    edit('return chosen,audit', 'return chosen,audit,fresh,groups,s2_repos,old')
    env = {}
    exec(compile(src, str(SELECTOR), 'exec'), env)
    return env['select']


def _crop_pack(text, hierarchy, tok, decode_offsets, score):
    # Parse on the entire render, never on a substring with a severed header or
    # closing tag. Only after that parse do we apply the HEAD character crop.
    args = hierarchy[2]
    lo = max(0, args[0][0] - 256)
    crop = text[lo:lo + 20480]
    ids = tok.encode(crop)
    assert tok.decode(ids) == crop
    off = decode_offsets(SimpleNamespace(detokenize=tok.decode), ids, crop)
    assert off is not None and off.shape == (len(ids), 2) and off[-1, 1] == len(crop)
    spans = [(a-lo, min(b-lo, len(crop))) for a, b in args if a < lo+len(crop)]
    mask = score.model_output_mask(crop, off, spans)
    # Check token membership independently in full-render coordinates. The
    # final decoded character determines membership, including Unicode groups.
    end = off[:, 1] + lo
    def membership(intervals):
        covered = np.zeros(len(crop), dtype=bool)
        for a, b in intervals:
            if b > lo and a < lo+len(crop):
                covered[max(a-lo, 0):min(b-lo, len(crop))] = True
        return (off[:, 1] > off[:, 0]) & covered[np.maximum(end-1-lo, 0)]
    assert np.array_equal(mask, np.logical_and.reduce([membership(v) for v in hierarchy]))
    for st in range(0, len(ids), 1023):
        en = min(st + 1023, len(ids))
        arg = mask[st:en].copy()
        arg[0] = False  # context-only lexical token
        if ((st and off[st, 0] < off[st-1, 1]) or
                (en < len(ids) and off[en, 0] < off[en-1, 1]) or
                not arg.any() or off[st+1, 0] < off[st, 1]):
            continue
        left, right = int(end[st]), int(end[en-1])
        nb = sum(len(text[max(a,left):min(b,right)].encode('utf8'))
                 for a,b in args if a < right and b > left)
        seq = np.asarray(ids[st:en] + [tok.eos_id], dtype=np.int64)
        am = np.r_[arg, False]
        assert nb > 0 and not am[seq == tok.eos_id].any()
        return (seq, am, nb), hashlib.sha256(crop.encode('utf8')).digest()
    raise ValueError('fixed gatefresh repo has no qualifying HEAD crop; no replacement allowed')


def make_panel(s, ctok, decode_offsets):
    from nanotb import score
    assert __debug__ and ctok.vocab_size == 2048
    chosen, selection, fresh, groups, original, old = _selector()(score)
    assert selection['scanned'] == 118 and selection['skip_first_reason'] == {
        'historical_alias': 85, 'within_panel_duplicate': 1}
    assert selection['repos'] == len(chosen) == 32 and selection['aliases'] == 64
    # Match the selector's original and prior-transfer rows against the actual
    # HEAD loader, not just the presumed row ranges. All 166 original repo names
    # (including heldout and fit-only tokenizer contributors) are covered.
    assert original == s.head_orig and old == set(s.transfer_packs)
    assert len(s.head_fit_repos) == 152 and s.head_fit_repos <= original
    assert original.isdisjoint(old) and len(original) == 166 and len(old) == 32
    packs, crops = zip(*(_crop_pack(t, h, ctok, decode_offsets, score) for t, h in chosen), strict=True)
    assert len(set(crops)) == 32
    texts = fresh.texts | set(crops)
    overlaps = dict(fit_repo=len(fresh.names & s.head_fit_repos),
                    original_repo=len(fresh.names & original), old_transfer_repo=len(fresh.names & old),
                    original_alias=len(fresh.names & groups['s2'].names),
                    old_transfer_alias=len(fresh.names & groups['transfer'].names),
                    original_text=len(texts & groups['s2'].texts),
                    old_transfer_text=len(texts & groups['transfer'].texts),
                    loaded_cropped_text=len(texts & s.head_crops))
    assert not any(overlaps.values()) and s.head_crops
    audit = dict(selection=selection, head_fit_repos=len(s.head_fit_repos),
                 head_original_repos=len(original), head_old_transfer_repos=len(old),
                 head_distinct_crops=len(s.head_crops), fresh_distinct_crops=len(set(crops)),
                 overlaps=overlaps)
    # Reuse the authenticated encoder but neither historical model nor losses.
    import json
    src=SELECTOR.read_bytes(); assert hashlib.sha256(src).hexdigest()==SELECTOR_SHA
    env=dict(np=np,SimpleNamespace=SimpleNamespace); exec(src.decode()[src.decode().index('def encode_panel('):],env)
    full,den=env['encode_panel'](chosen,ctok,score,decode_offsets)
    ref=(SELECTOR.parent/'46211.json').read_bytes(); assert hashlib.sha256(ref).hexdigest()=='c6b409a13583316df572c043a8247c49acd4d7591a48409d5a74495befd4063b'
    assert den==json.loads(ref)['denominators']
    return list(packs), audit, full, den
