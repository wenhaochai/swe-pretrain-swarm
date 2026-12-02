"""Fast zero-hardcoding token-ID stream tagger for ANY BPE tokenizer (MarinTok 128K, CopyTikTok 32K).

Handles BPE boundary merges (e.g. `>\\n`, `]</`, `><`) cleanly by anchoring on invariant tag core
tokens derived at runtime from `tok.encode(...)` + precomputed boundary-character token sets from
`tok.decode([i])`. Tags 32K windows directly from `/data/train/tokens.bin` in ~2-3 ms (0.000s startup).
"""

import time
import numpy as np
from tokenizers import Tokenizer


def _find_subseq(arr: np.ndarray, pat: np.ndarray) -> np.ndarray:
    m = len(pat)
    n = len(arr)
    if m == 0 or n < m:
        return np.empty(0, dtype=np.int64)
    if m == 1:
        return np.flatnonzero(arr == pat[0])
    cand = np.flatnonzero(arr[: n - m + 1] == pat[0])
    if len(cand) == 0:
        return cand
    mask = np.ones(len(cand), dtype=bool)
    for k in range(1, m):
        mask &= arr[cand + k] == pat[k]
    return cand[mask]


class TokenStreamTagger:
    """Trunk-agnostic, zero-hardcoding runtime token-ID tagger for `tokens.bin` windows."""

    def __init__(self, tok, mask_empty_args: bool = True):
        self.mask_empty_args = bool(mask_empty_args)

        def _enc(s: str) -> np.ndarray:
            r = tok.encode(s, add_special_tokens=False) if "Tokenizer" in type(tok).__name__ else tok.encode(s)
            ids = r.ids if hasattr(r, "ids") else r
            return np.asarray(ids, dtype=np.int64)

        def _dec1(i: int) -> str:
            if hasattr(tok, "decode"):
                try:
                    return tok.decode([i], skip_special_tokens=False)
                except TypeError:
                    return tok.decode([i])
            return ""

        vocab_sz = tok.get_vocab_size() if hasattr(tok, "get_vocab_size") else int(getattr(tok, "vocab_size", 0))
        self.sh_id = int(_enc("<|start_header_id|>")[0]) if len(_enc("<|start_header_id|>")) == 1 else -1
        self.eh_id = int(_enc("<|end_header_id|>")[0]) if len(_enc("<|end_header_id|>")) == 1 else -1
        self.eot_id = int(_enc("<|eot_id|>")[0]) if len(_enc("<|eot_id|>")) == 1 else -1

        self.role_user = int(_enc("user")[0])
        self.role_asst = int(_enc("assistant")[0])
        self.role_tool = int(_enc("tool")[0])

        # Derive invariant tag cores by encoding in realistic newline context `\n<tag>\n` and stripping boundaries
        def _tag_core(open_tag: str, close_tag: str):
            eo = _enc("\n" + open_tag + "\n")
            ec = _enc("\n" + close_tag + "\n")
            # Interior tokens whose decoded text lies inside the tag name (strip leading '<'/'</' and trailing '>')
            def _core_of(ids_arr, tag_name):
                decs = [_dec1(int(i)) for i in ids_arr]
                # Find contiguous slice covering tag_name
                s_all = "".join(decs)
                p0 = s_all.find(tag_name)
                if p0 < 0:
                    return ids_arr
                p1 = p0 + len(tag_name)
                cur = 0
                lo_t, hi_t = None, None
                for ti, d in enumerate(decs):
                    nxt = cur + len(d)
                    if nxt > p0 and cur < p1:
                        if lo_t is None:
                            lo_t = ti
                        hi_t = ti + 1
                    cur = nxt
                return ids_arr[lo_t:hi_t] if lo_t is not None else ids_arr
            name = open_tag.strip("<>")
            return _core_of(eo, name), _core_of(ec, name)

        self.tc_open_core, self.tc_close_core = _tag_core("<tool_call>", "</tool_call>")
        self.tr_open_core, self.tr_close_core = _tag_core("<tool_response>", "</tool_response>")
        self.th_open_core, self.th_close_core = _tag_core("<think>", "</think>")
        # Arguments key patterns (also with leading comma/space)
        self.p_args_list = [_enc(' "arguments":'), _enc('"arguments":'), _enc(', "arguments":')]

        # Build fast boolean lookup tables (size vocab_sz) for boundary checks
        self.ends_lt = np.zeros(vocab_sz, dtype=bool)
        self.ends_ltslash = np.zeros(vocab_sz, dtype=bool)
        self.starts_gt = np.zeros(vocab_sz, dtype=bool)
        self.has_lt = np.zeros(vocab_sz, dtype=bool)
        self.has_ltslash = np.zeros(vocab_sz, dtype=bool)
        self.has_open_brace = np.zeros(vocab_sz, dtype=bool)
        self.has_close_brace = np.zeros(vocab_sz, dtype=bool)
        self.has_empty_brace = np.zeros(vocab_sz, dtype=bool)

        for i in range(vocab_sz):
            s = _dec1(i)
            if not s:
                continue
            if s.endswith("<"):
                self.ends_lt[i] = True
            if s.endswith("</"):
                self.ends_ltslash[i] = True
            if s.startswith(">"):
                self.starts_gt[i] = True
            if "<" in s:
                self.has_lt[i] = True
            if "</" in s:
                self.has_ltslash[i] = True
            if "{}" in s:
                self.has_empty_brace[i] = True
            if "{" in s:
                self.has_open_brace[i] = True
            if "}" in s:
                self.has_close_brace[i] = True

    def _find_xml_tags(self, ids: np.ndarray, open_core: np.ndarray, close_core: np.ndarray):
        """Return (open_starts, open_ends, close_starts, close_ends) token index arrays."""
        T = len(ids)
        def _scan(core, is_close):
            hits = _find_subseq(ids, core)
            if len(hits) == 0:
                return np.empty(0, dtype=np.int64), np.empty(0, dtype=np.int64)
            m = len(core)
            c0_has = self.has_ltslash[core[0]] if is_close else (self.has_lt[core[0]] and not self.has_ltslash[core[0]])
            cm_has_gt = self.starts_gt[core[-1]]
            s_out, e_out = [], []
            for h in hits:
                hi = int(h)
                # Left boundary check
                if c0_has:
                    st = hi
                else:
                    if hi == 0:
                        continue
                    prev = int(ids[hi - 1])
                    ok_l = bool(self.ends_ltslash[prev]) if is_close else bool(self.ends_lt[prev])
                    if not ok_l:
                        continue
                    st = hi - 1
                # Right boundary check
                end_i = hi + m
                if not cm_has_gt:
                    if end_i >= T or not bool(self.starts_gt[int(ids[end_i])]):
                        continue
                    end_i += 1
                s_out.append(st)
                e_out.append(end_i)
            return np.asarray(s_out, dtype=np.int64), np.asarray(e_out, dtype=np.int64)

        os_, oe_ = _scan(open_core, False)
        cs_, ce_ = _scan(close_core, True)
        return os_, oe_, cs_, ce_

    def tag_window(self, ids: np.ndarray, promote_copy: bool = True) -> np.ndarray:
        """Tag `ids` (`int64[T]`) into `uint8[T]` categories `0..7`."""
        T = len(ids)
        cats = np.zeros(T, dtype=np.uint8)
        if T == 0:
            return cats

        # 1. Role headers
        if self.sh_id >= 0 and self.eh_id >= 0:
            sh_pos = np.flatnonzero(ids == self.sh_id)
            eh_pos = np.flatnonzero(ids == self.eh_id)
            eot_pos = np.flatnonzero(ids == self.eot_id) if self.eot_id >= 0 else np.empty(0, dtype=np.int64)
            if len(sh_pos) > 0 and sh_pos[0] > 0:
                cats[: sh_pos[0]] = 2
            elif len(sh_pos) == 0:
                cats[:] = 2
            for idx_i, sp in enumerate(sh_pos):
                if sp + 2 >= T:
                    continue
                role_tok = int(ids[sp + 1])
                eh_i = int(np.searchsorted(eh_pos, sp + 1))
                if eh_i >= len(eh_pos) or eh_pos[eh_i] > sp + 6:
                    continue
                body_lo = int(eh_pos[eh_i]) + 1
                body_hi = int(sh_pos[idx_i + 1]) if (idx_i + 1 < len(sh_pos)) else T
                if len(eot_pos) > 0:
                    ei = int(np.searchsorted(eot_pos, body_lo))
                    if ei < len(eot_pos) and int(eot_pos[ei]) < body_hi:
                        body_hi = int(eot_pos[ei])
                if role_tok == self.role_user:
                    cats[body_lo:body_hi] = 1
                elif role_tok == self.role_tool:
                    cats[body_lo:body_hi] = 2
                elif role_tok == self.role_asst:
                    cats[body_lo:body_hi] = 4

        # 2. <tool_response>...</tool_response> -> 2
        tr_os, _, tr_cs, tr_ce = self._find_xml_tags(ids, self.tr_open_core, self.tr_close_core)
        if len(tr_os) or len(tr_cs):
            if len(tr_cs) > 0 and (len(tr_os) == 0 or tr_cs[0] < tr_os[0]):
                cats[: int(tr_ce[0])] = 2
            for o in tr_os:
                ci = int(np.searchsorted(tr_cs, o))
                hi = int(tr_ce[ci]) if ci < len(tr_ce) else T
                cats[int(o) : hi] = 2

        # 3. <think>...</think> -> 3
        th_os, _, th_cs, th_ce = self._find_xml_tags(ids, self.th_open_core, self.th_close_core)
        if len(th_os) or len(th_cs):
            if len(th_cs) > 0 and (len(th_os) == 0 or th_cs[0] < th_os[0]):
                cats[: int(th_ce[0])] = 3
            for o in th_os:
                ci = int(np.searchsorted(th_cs, o))
                hi = int(th_ce[ci]) if ci < len(th_ce) else T
                cats[int(o) : hi] = 3

        # 4. <tool_call>...</tool_call> -> 5, arguments value -> 6
        tc_os, tc_oe, tc_cs, tc_ce = self._find_xml_tags(ids, self.tc_open_core, self.tc_close_core)

        def _tag_tc_span(o_s: int, o_e: int, c_s: int, c_e: int):
            cats[o_s:c_e] = 5
            seg = ids[o_e:c_s]
            if len(seg) < 3:
                return
            arg_start = -1
            for pat in self.p_args_list:
                hits = _find_subseq(seg, pat)
                if len(hits) > 0:
                    arg_start = int(hits[0]) + len(pat)
                    break
            if arg_start < 0 or arg_start >= len(seg):
                return
            if self.mask_empty_args:
                if bool(self.has_empty_brace[int(seg[arg_start])]):
                    return
                if (
                    (len(seg) - arg_start) <= 3
                    and bool(self.has_open_brace[int(seg[arg_start])])
                    and bool(self.has_close_brace[int(seg[min(len(seg) - 1, arg_start + 1)])])
                ):
                    return
            arg_end = len(seg)
            while arg_end > arg_start and not bool(self.has_close_brace[int(seg[arg_end - 1])]):
                arg_end -= 1
            if arg_end > arg_start:
                cats[o_e + arg_start : o_e + arg_end] = 6

        # Handle window starting mid-<tool_call> (first close precedes first open)
        if len(tc_cs) > 0 and (len(tc_os) == 0 or int(tc_cs[0]) < int(tc_os[0])):
            _tag_tc_span(0, 0, int(tc_cs[0]), int(tc_ce[0]))
        for idx_o in range(len(tc_os)):
            o_s = int(tc_os[idx_o])
            o_e = int(tc_oe[idx_o])
            ci = int(np.searchsorted(tc_cs, o_e))
            c_s = int(tc_cs[ci]) if ci < len(tc_cs) else T
            c_e = int(tc_ce[ci]) if ci < len(tc_ce) else T
            _tag_tc_span(o_s, o_e, c_s, c_e)

        # 5. Window-scoped 24-bit bigram copy promotion (cat=6 -> cat=7)
        if promote_copy and T >= 2:
            p6 = np.flatnonzero(cats == 6)
            p6 = p6[p6 >= 1]
            if len(p6) > 0:
                bg = (ids[:-1] << 24) | ids[1:]
                i6 = p6 - 1
                uniq, inv = np.unique(bg[i6], return_inverse=True)
                U = len(uniq)
                idx_c = np.searchsorted(uniq, bg)
                hit = (idx_c < U) & (uniq[np.minimum(idx_c, U - 1)] == bg)
                q_c = np.flatnonzero(hit)
                u_c = idx_c[q_c]
                first_q = np.full(U, T + 1, dtype=np.int64)
                if len(q_c) > 0:
                    np.minimum.at(first_q, u_c, q_c)
                has_ant = first_q[inv] < i6
                if np.any(has_ant):
                    cats[p6[has_ant]] = 7

        return cats


if __name__ == "__main__":
    tok = Tokenizer.from_file("/data/tokenizer/tokenizer.json")
    t_init = time.perf_counter()
    tagger = TokenStreamTagger(tok, mask_empty_args=True)
    print(f"Init TokenStreamTagger in {(time.perf_counter()-t_init)*1000:.1f}ms")
    print(f"  cores: tc={tagger.tc_open_core.tolist()}/{tagger.tc_close_core.tolist()} "
          f"tr={tagger.tr_open_core.tolist()}/{tagger.tr_close_core.tolist()} "
          f"th={tagger.th_open_core.tolist()}/{tagger.th_close_core.tolist()}")

    toks = np.memmap("/data/train/tokens.bin", dtype=np.uint32, mode="r")
    T = 32768
    t0 = time.perf_counter()
    all_c = []
    for w in range(32):
        win = np.asarray(toks[w * T : (w + 1) * T], dtype=np.int64)
        all_c.append(tagger.tag_window(win, promote_copy=True))
    dt = time.perf_counter() - t0
    cat_all = np.concatenate(all_c)
    bc = np.bincount(cat_all, minlength=8)
    tot = len(cat_all)
    print(f"Tagged 32 x 32K windows ({tot/1e6:.2f}M tok) in {dt*1000:.1f}ms ({dt*1000/32:.2f} ms/win, {tot/dt/1e6:.2f}M tok/s)")
    names = ["sys/hdr", "user", "obs", "think", "reply", "tc_hdr", "arg_syn", "arg_cpy"]
    for i, nm in enumerate(names):
        print(f"  cat={i} ({nm:7s}): {100.0*bc[i]/tot:5.2f}%")
    print(f"  TOTAL args (6+7): {100.0*(bc[6]+bc[7])/tot:5.2f}% (copy share={100.0*bc[7]/max(1,bc[6]+bc[7]):4.1f}%)")
    dens = [100.0 * float(((tagger.tag_window(np.asarray(toks[w*T:(w+1)*T], dtype=np.int64), promote_copy=False) >= 6)).mean()) for w in range(64)]
    a = np.array(dens)
    print(f"  64-win tokens.bin 32K arg%: mean={a.mean():.2f}% min={a.min():.2f}% p10={np.percentile(a,10):.2f}% p50={np.percentile(a,50):.2f}% p90={np.percentile(a,90):.2f}% max={a.max():.2f}%")
