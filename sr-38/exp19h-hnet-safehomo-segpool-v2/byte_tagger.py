"""Fast C-speed UTF-8 byte-level + window-local canonical 2-gram semantic span tagger.

10-state semantic category mapping (aligned with data_ref v2 + Group-B copy-source curriculum):
  0: BOS / EOS / pad / masked
  1: system prompt body
  2: user prompt body (strictly separated from tool observations)
  3: assistant reply (outside <think> and <tool_call>)
  4: assistant <think>...</think>
  5: <tool_call> JSON shell (tags + wrapper outside arguments)
  6: <tool_args> synthesized (`args_synth`, novel inside current window/doc)
  7: <tool_args> copied (`args_copy`, antecedent canonical 2-gram present earlier in same window/doc)
  8: `copy_src` (rare `occ <= 24` antecedent in tool_dead/think matched by a strictly later <tool_args>)
  9: `tool_dead` (role=tool/ipython, <tool_response>...</tool_response>, and turn headers)
"""
import re
import numpy as np

_HEADER_RE = re.compile(
    rb"<\|start_header_id\|>(system|user|assistant|ipython|tool)<\|end_header_id\|>\s*"
    rb"|<\|im_start\|>(system|user|assistant|tool)\s*"
)
_TURN_END_RE = re.compile(rb"<\|eot_id\|>|<\|eom_id\|>|<\|im_end\|>")
_TOOL_RESP_RE = re.compile(rb"<tool_response>.*?</tool_response>", re.DOTALL)
_THINK_RE = re.compile(rb"<think>.*?</think>", re.DOTALL)
_TOOL_CALL_RE = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
_TOOL_ARGS_RE = re.compile(
    rb'<tool_call>\s*\{\s*"name"\s*:\s*"[^"]*"\s*,\s*"arguments"\s*:\s*(.*?)\}\s*</tool_call>',
    re.DOTALL,
)


def tag_utf8_bytes(raw: bytes) -> np.ndarray:
    """Return uint8 category array of shape [len(raw)] separating user (2) from tool_dead (9)."""
    n = len(raw)
    cats = np.full(n, 2, dtype=np.uint8)
    if n == 0:
        return cats

    headers = list(_HEADER_RE.finditer(raw))
    if headers:
        cats[: headers[0].start()] = 1
        for i, m in enumerate(headers):
            role = m.group(1) or m.group(2)
            seg_st = m.end()
            seg_en = headers[i + 1].start() if (i + 1) < len(headers) else n
            # Role header bytes themselves carry tool_dead/structural weight (9), except system (1)
            cats[m.start() : seg_st] = 1 if role == b"system" else 9
            if role == b"system":
                cats[seg_st:seg_en] = 1
            elif role == b"assistant":
                cats[seg_st:seg_en] = 3
            elif role in (b"tool", b"ipython"):
                cats[seg_st:seg_en] = 9
            else:
                cats[seg_st:seg_en] = 2

    # Qwen/Hermes-style <tool_response>...</tool_response> embedded inside user turns -> tool_dead (9)
    for m in _TOOL_RESP_RE.finditer(raw):
        cats[m.start() : m.end()] = 9

    # Turn-end tokens outside assistant turns -> tool_dead (9)
    for m in _TURN_END_RE.finditer(raw):
        s, e = m.span()
        if cats[s] != 3:
            cats[s:e] = 9

    # Refine assistant spans: <think> (4), <tool_call> shell (5), and exact <tool_args> (6)
    for m in _THINK_RE.finditer(raw):
        cats[m.start() : m.end()] = 4
    for m in _TOOL_CALL_RE.finditer(raw):
        cats[m.start() : m.end()] = 5
    for m in _TOOL_ARGS_RE.finditer(raw):
        a, b = m.span(1)
        cats[a:b] = 6

    return cats


def tag_window_copy_2grams(
    ids: np.ndarray,
    cats: np.ndarray,
    canon_lut: np.ndarray | None,
    bos_id: int,
    max_rare_occ: int = 24,
) -> np.ndarray:
    """Doc-isolated window-local canonical 2-gram prequential split (6 vs 7) + hindsight copy_src (8).
    Runs in ~0.18 ms per 32K window inside off-GIL workers.
    """
    n_ids = len(ids)
    if n_ids < 2:
        return cats
    arg_pos = np.flatnonzero(cats == 6)
    if len(arg_pos) == 0:
        return cats
    arg_pos = arg_pos[arg_pos >= 1]
    if len(arg_pos) == 0:
        return cats

    out_cats = cats.copy()
    ids64 = np.asarray(ids, dtype=np.int64)
    canon_ids = canon_lut[ids64] if canon_lut is not None else ids64
    doc_id = np.cumsum(ids64 == int(bos_id), dtype=np.int64)

    # Ignore cross-document boundary 2-grams
    same_doc = doc_id[:-1] == doc_id[1:]
    arg_pos = arg_pos[same_doc[arg_pos - 1]]
    if len(arg_pos) == 0:
        return out_cats

    bg_canon = (doc_id[:-1] << 32) | (canon_ids[:-1] << 16) | (canon_ids[1:] & 0xFFFF)
    i_arg = arg_pos - 1

    arg_keys = bg_canon[i_arg]
    uniq_keys, inv_arg = np.unique(arg_keys, return_inverse=True)
    U = len(uniq_keys)
    if U == 0:
        return out_cats

    last_i_arg = np.full(U, -1, dtype=np.int64)
    np.maximum.at(last_i_arg, inv_arg, i_arg)

    idx_c = np.searchsorted(uniq_keys, bg_canon)
    hit_c = same_doc & (idx_c < U) & (uniq_keys[np.minimum(idx_c, U - 1)] == bg_canon)
    q_c = np.flatnonzero(hit_c)
    u_c = idx_c[q_c]

    first_q = np.full(U, n_ids + 1, dtype=np.int64)
    if len(q_c) > 0:
        np.minimum.at(first_q, u_c, q_c)

    is_copy = first_q[inv_arg] < i_arg
    out_cats[arg_pos[is_copy]] = 7

    occ_u = np.bincount(u_c, minlength=U)
    rare_u = occ_u <= max_rare_occ
    if len(q_c) > 0:
        valid_qc = q_c[(q_c < last_i_arg[u_c]) & rare_u[u_c]]
        if len(valid_qc) > 0:
            src_mask = np.zeros(n_ids, dtype=bool)
            src_mask[valid_qc] = True
            src_mask[valid_qc + 1] = True
            # Promote rare antecedent tokens inside tool_dead (9) or think (4) -> copy_src (8)
            out_cats[src_mask & ((out_cats == 9) | (out_cats == 4))] = 8

    return out_cats
