"""Pure-CPU tokenizer (`CopyTikTok` with runtime `system_bodies` macros), RFC-8259 transducer tables,
and `AtomicThinkMixin` + `ToolArgsTokenTagger` (zero `torch` imports so `extra_worker.py` stays lightweight).
"""
import base64
import json
import os
import re

import numpy as np

BOS_ID, EOS_ID = 128000, 128001

ISO_HOMO_COPY_BPE_PAT = (
    r'[\r\n]+ *\p{N}{1,6}\t|'
    r'(?:\\\\[nrt])+[\t ]*|(?:\\[nrt])+[\t ]*|'
    r' ?(?:\\\\["\'\\])+[^\s\\\p{L}\p{N}"]*| ?(?:\\["\'\\])+[^\s\\\p{L}\p{N}"]*|\\u[0-9a-fA-F]{4}|'
    r'(?:\'s|\'t|\'re|\'ve|\'m|\'ll|\'d)|'
    r'[^\r\n\t"\p{L}\p{N}\\]?\p{L}+|\p{N}{1,3}|'
    r' ?[^\s\\\p{L}\p{N}]+|\\+|[\r\n]+[\t ]*|\t+| +|\s+'
)
HOMO_COPY_BPE_PAT = ISO_HOMO_COPY_BPE_PAT
COPY_BPE_PAT = ISO_HOMO_COPY_BPE_PAT

THINK_B = re.compile(rb"<think>.*?</think>", re.DOTALL)
TOOL_B = re.compile(rb"<tool_call>.*?</tool_call>", re.DOTALL)
ARGS_B = re.compile(
    rb'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.DOTALL,
)
_RE_GUTTER_BYTES = re.compile(rb"^(?:[\r\n]+ *)?[0-9]{1,6}\t$")


class CopyTikTok:
    """Lossless byte-level BPE tokenizer backed by tiktoken with O(N) bit-exact UTF-8 character offsets
    and runtime-learned frequent `<system>` body macro tokens (`system_bodies`, 0 hardcoded strings).
    """

    def __init__(
        self,
        pat_str: str,
        mergeable_ranks: dict,
        special_tokens: dict,
        vocab_size: int,
        bos_id: int,
        eos_id: int,
        system_bodies: dict = None,
    ):
        import tiktoken

        self.pat_str = pat_str
        self.mergeable_ranks = mergeable_ranks
        self.special_tokens = dict(special_tokens)
        self.system_bodies = {str(k): int(v) for k, v in (system_bodies or {}).items()}
        self.bos_id = int(bos_id)
        self.eos_id = int(eos_id)
        max_id = max(
            max(mergeable_ranks.values()) if mergeable_ranks else 0,
            max(special_tokens.values()) if special_tokens else 0,
            max(self.system_bodies.values()) if self.system_bodies else 0,
            self.bos_id,
            self.eos_id,
        )
        self.vocab_size = max(int(vocab_size), max_id + 1)
        self._enc = tiktoken.Encoding(
            name="copy_tiktok",
            pat_str=pat_str,
            mergeable_ranks=mergeable_ranks,
            special_tokens=self.special_tokens,
        )
        pb = [b""] * self.vocab_size
        for b_seq, idx in mergeable_ranks.items():
            pb[idx] = b_seq
        for s, idx in self.special_tokens.items():
            pb[idx] = s.encode("utf-8")
        for s_body, idx in self.system_bodies.items():
            pb[idx] = s_body.encode("utf-8")
        self.pb = pb
        self.pb_lens = np.array([len(b) for b in pb], dtype=np.int32)
        char_len = [-1] * self.vocab_size
        ps = [None] * self.vocab_size
        for idx, b in enumerate(pb):
            try:
                dec_s = b.decode("utf-8")
                char_len[idx] = len(dec_s)
                ps[idx] = dec_s
            except UnicodeDecodeError:
                char_len[idx] = -1
        self.char_len = char_len
        self.ps = ps

        self._sys_anchors = []
        if self.system_bodies:
            sh = "<|start_header_id|>"
            eh = "<|end_header_id|>"
            eot = "<|eot_id|>"
            if sh in self.special_tokens and eh in self.special_tokens and eot in self.special_tokens:
                self._sys_anchors.append((f"{sh}system{eh}", eot))
            im_s = "<|im_start|>"
            im_e = "<|im_end|>"
            if im_s in self.special_tokens and im_e in self.special_tokens:
                self._sys_anchors.append((f"{im_s}system", im_e))

    def _split_sys_body(self, text: str):
        if not self._sys_anchors or not text:
            return None, None, None
        for hdr, end_tok in self._sys_anchors:
            i = text.find(hdr, 0, 512)
            if i < 0:
                continue
            b0 = i + len(hdr)
            b1 = text.find(end_tok, b0)
            if b1 <= b0:
                continue
            mid = self.system_bodies.get(text[b0:b1])
            if mid is not None:
                return text[:b0], mid, text[b1:]
        return None, None, None

    def encode(self, text: str) -> list:
        pre, mid, post = self._split_sys_body(text)
        if mid is None:
            return self._enc.encode(text, allowed_special="all")
        return (
            self._enc.encode(pre, allowed_special="all")
            + [mid]
            + self._enc.encode(post, allowed_special="all")
        )

    def encode_to_numpy(self, text: str) -> np.ndarray:
        pre, mid, post = self._split_sys_body(text)
        if mid is None:
            return self._enc.encode_to_numpy(text, allowed_special="all")
        a = self._enc.encode_to_numpy(pre, allowed_special="all")
        b = self._enc.encode_to_numpy(post, allowed_special="all")
        out = np.empty(len(a) + 1 + len(b), dtype=a.dtype)
        out[:len(a)] = a
        out[len(a)] = mid
        out[len(a) + 1:] = b
        return out

    def encode_batch(self, texts: list, num_threads: int = 4) -> list:
        nt = max(1, int(num_threads))
        if not self._sys_anchors:
            return self._enc.encode_batch(texts, num_threads=nt, allowed_special="all")
        n = len(texts)
        plain_idx = []
        plain_txt = []
        macro_jobs = []
        sub_txts = []
        for idx, t in enumerate(texts):
            pre, mid, post = self._split_sys_body(t)
            if mid is None:
                plain_idx.append(idx)
                plain_txt.append(t)
            else:
                p_i = len(sub_txts)
                sub_txts.append(pre)
                sub_txts.append(post)
                macro_jobs.append((idx, mid, p_i))
        out = [None] * n
        if plain_txt:
            enc_p = self._enc.encode_batch(plain_txt, num_threads=nt, allowed_special="all")
            for idx, ids in zip(plain_idx, enc_p):
                out[idx] = ids
        if sub_txts:
            enc_s = self._enc.encode_batch(sub_txts, num_threads=nt, allowed_special="all")
            for idx, mid, p_i in macro_jobs:
                out[idx] = enc_s[p_i] + [mid] + enc_s[p_i + 1]
        return out

    def decode(self, ids) -> str:
        if isinstance(ids, (list, tuple)):
            n = len(ids)
            if n == 0:
                return ""
            if n == 1:
                t0 = int(ids[0])
                if 0 <= t0 < self.vocab_size:
                    s0 = self.ps[t0]
                    if s0 is not None:
                        return s0
                    return self.pb[t0].decode("utf-8", errors="replace")
            elif n == 2:
                t0, t1 = int(ids[0]), int(ids[1])
                if 0 <= t0 < self.vocab_size and 0 <= t1 < self.vocab_size:
                    s0, s1 = self.ps[t0], self.ps[t1]
                    if s0 is not None and s1 is not None:
                        return s0 + s1
        pb = self.pb
        return b"".join(pb[int(i)] for i in ids).decode("utf-8", errors="replace")

    def token_to_id(self, s: str):
        if s in self.special_tokens:
            return self.special_tokens[s]
        if s in self.system_bodies:
            return self.system_bodies[s]
        b = s.encode("utf-8")
        return self.mergeable_ranks.get(b)

    def token_offsets(self, text: str) -> list:
        ids = self.encode(text)
        n = len(ids)
        if n == 0:
            return []
        clen = self.char_len
        pb = self.pb
        out = [None] * n
        pos = 0
        buf = b""
        read = 0
        for i, tid in enumerate(ids):
            if not buf:
                cl = clen[tid]
                if cl >= 0:
                    end = pos + cl
                    out[i] = (pos, end)
                    pos = end
                    read = i + 1
                    continue
            buf += pb[tid]
            try:
                s = buf.decode("utf-8")
            except UnicodeDecodeError:
                continue
            end = pos + len(s)
            for j in range(read, i + 1):
                out[j] = (pos, end)
            pos = end
            buf = b""
            read = i + 1
        if read < n:
            for j in range(read, n):
                out[j] = (pos, pos)
        return out

    def save(self, path: str):
        n_merge = (max(self.mergeable_ranks.values()) + 1) if self.mergeable_ranks else 0
        ordered = [None] * n_merge
        for b_seq, idx in self.mergeable_ranks.items():
            ordered[idx] = base64.b64encode(b_seq).decode("ascii")
        payload = {
            "type": "copy_tiktok",
            "pat_str": self.pat_str,
            "vocab_size": self.vocab_size,
            "bos_id": self.bos_id,
            "eos_id": self.eos_id,
            "special_tokens": self.special_tokens,
            "tokens_b64": ordered,
        }
        if self.system_bodies:
            payload["system_bodies_b64"] = {
                base64.b64encode(k.encode("utf-8")).decode("ascii"): int(v)
                for k, v in self.system_bodies.items()
            }
        tmp = path + f".tmp.{os.getpid()}"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(payload, f, separators=(",", ":"))
        os.replace(tmp, path)

    @classmethod
    def load(cls, path: str):
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        mergeable_ranks = {}
        for idx, b64 in enumerate(d["tokens_b64"]):
            if b64 is not None:
                mergeable_ranks[base64.b64decode(b64)] = idx
        sys_bodies = {}
        for k_b64, v in d.get("system_bodies_b64", {}).items():
            sys_bodies[base64.b64decode(k_b64.encode("ascii")).decode("utf-8")] = int(v)
        return cls(
            pat_str=d["pat_str"],
            mergeable_ranks=mergeable_ranks,
            special_tokens={k: int(v) for k, v in d["special_tokens"].items()},
            vocab_size=int(d["vocab_size"]),
            bos_id=int(d["bos_id"]),
            eos_id=int(d["eos_id"]),
            system_bodies=sys_bodies,
        )


def rfc8259_escape_bytes(b: bytes) -> bytes:
    """Exact RFC-8259 (`json.dumps`) byte-level string escaping homomorphism (`\\`, `\"`, `\n`, `\r`, `\t`)."""
    out = bytearray()
    for ch in b:
        if ch == 92:
            out.extend(b"\\\\")
        elif ch == 34:
            out.extend(b'\\"')
        elif ch == 10:
            out.extend(b"\\n")
        elif ch == 13:
            out.extend(b"\\r")
        elif ch == 9:
            out.extend(b"\\t")
        else:
            out.append(ch)
    return bytes(out)


def build_transducer_conjugate_tables(tok, vocab_size: int):
    """Constructs escape-conjugate and canonical surface tables over `CopyTikTok`."""
    phi_train = np.full(vocab_size, -1, dtype=np.int64)
    bij_lut = np.full(vocab_size, -1, dtype=np.int64)
    canon_lut = np.arange(vocab_size, dtype=np.int64)
    stats = {"n_bij_pairs": 0, "n_sec_escape": 0, "n_gutter_trans": 0}
    if not isinstance(tok, CopyTikTok):
        return phi_train, bij_lut, canon_lut, stats

    specials_set = set(tok.special_tokens.values()) | set(getattr(tok, "system_bodies", {}).values())
    mr = tok.mergeable_ranks

    fwd_edges = {}
    escaped_targets = set()
    for b_seq, tid in mr.items():
        if tid < 0 or tid >= vocab_size or tid in specials_set or not b_seq:
            continue
        b_esc = rfc8259_escape_bytes(b_seq)
        if b_esc != b_seq:
            dst = mr.get(b_esc, -1)
            if 0 <= dst < vocab_size and dst != tid and dst not in specials_set:
                fwd_edges[int(tid)] = int(dst)
                escaped_targets.add(int(dst))

    n_bij = 0
    for src, dst in sorted(fwd_edges.items()):
        if src not in escaped_targets:
            if bij_lut[src] < 0 and bij_lut[dst] < 0:
                bij_lut[src] = dst
                bij_lut[dst] = src
                phi_train[src] = dst
                phi_train[dst] = src
                canon_lut[dst] = src
                n_bij += 1

    n_sec = 0
    for src, dst in sorted(fwd_edges.items()):
        if src in escaped_targets:
            if phi_train[dst] < 0 and dst != src:
                phi_train[dst] = src
                n_sec += 1
            canon_lut[dst] = int(canon_lut[src])

    nl_raw_id = mr.get(b"\n", -1)
    nl_esc_id = mr.get(b"\\n", -1)
    n_gut = 0
    for b_seq, tid in sorted(mr.items(), key=lambda kv: kv[1]):
        if tid < 0 or tid >= vocab_size or tid in specials_set:
            continue
        if _RE_GUTTER_BYTES.match(b_seq):
            if 0 <= nl_raw_id < vocab_size:
                canon_lut[tid] = nl_raw_id
            if 0 <= nl_esc_id < vocab_size and phi_train[tid] < 0 and tid != nl_esc_id:
                phi_train[tid] = nl_esc_id
            n_gut += 1

    stats["n_bij_pairs"] = int(n_bij)
    stats["n_sec_escape"] = int(n_sec)
    stats["n_gutter_trans"] = int(n_gut)
    return phi_train, bij_lut, canon_lut, stats


class _BaseToolArgsTagger:
    def __init__(self, tok: CopyTikTok, mask_empty_args: bool = False):
        self.mask_empty_args = bool(mask_empty_args)
        self.pb = tok.pb
        self.pb_lens = tok.pb_lens
        self.sh_id = tok.token_to_id("<|start_header_id|>")
        self.eh_id = tok.token_to_id("<|end_header_id|>")
        self.eot_id = tok.token_to_id("<|eot_id|>")
        self.asst_ids = tok.encode("assistant")
        self.user_ids = tok.encode("user")
        self.sys_ids = tok.encode("system")
        phi_train, bij_lut, canon_lut, conj_stats = build_transducer_conjugate_tables(tok, tok.vocab_size)
        self.phi_arr = phi_train
        self.bij_lut = bij_lut
        self.canon_lut = canon_lut
        self.conj_stats = conj_stats
        self.enabled = (
            self.sh_id is not None
            and self.eh_id is not None
            and self.eot_id is not None
            and len(self.asst_ids) >= 1
        )

    @staticmethod
    def _match_role(ids, p: int, role_ids, eh_id: int) -> bool:
        rl = len(role_ids)
        if rl == 0 or p + 1 + rl >= len(ids):
            return False
        if ids[p + 1] != role_ids[0] or ids[p + 1 + rl] != eh_id:
            return False
        if rl > 1:
            for k in range(1, rl):
                if ids[p + 1 + k] != role_ids[k]:
                    return False
        return True


class AtomicThinkMixin:
    """Exact CPU training role tagger fast path (`sr-30`/`sr-52`/`sr-70`), extended with optional
    `mask_empty_args` (`cat 9` zero-weight mask on empty `{}` `<tool_args>` in heterogeneous `extra/`).

    Categories:
      0: `tool_resp`  (<tool_response> / uncategorized header tokens)
      1: `sys`        (system prompt body)
      2: `user`       (user prompt body)
      3: `think`      (<think>...</think> chain-of-thought)
      4: `reply`      (assistant prose reply outside think & tool_call)
      5: `tc_shell`   (<tool_call> JSON envelope outside arguments payload)
      6: `args_synth` (novel tool_args token whose canonical 2-gram was NOT seen earlier)
      7: `args_copy`  (copied tool_args token whose canonical 2-gram WAS seen earlier)
      8: `copy_src`   (<tool_response> or <think> antecedent token matched by a strictly later tool_args 2-gram)
      9: `empty_args` (optional masked `{}` `<tool_args>` in `extra/` when `mask_empty_args=True`)
    """

    def __init__(self, tok: CopyTikTok, mask_empty_args: bool = False):
        super().__init__(tok, mask_empty_args=mask_empty_args)
        self.think_open = tok.token_to_id("<think>")
        self.think_close = tok.token_to_id("</think>")
        self.lf = tok.token_to_id("\n")
        self.slow = np.array([not p or b"<" in p for p in tok.pb], dtype=bool)

    def think_prefix(self, body):
        if self.think_open is None or self.think_close is None or not len(body):
            return 0
        i = int(body[0] == self.lf)
        if len(body) <= i or body[i] != self.think_open:
            return 0
        close = np.flatnonzero(body[i + 1:] == self.think_close)
        end = i + 1 + int(close[0]) if len(close) else len(body)
        if self.slow[body[i + 1:end]].any():
            return 0
        return end + (end < len(body))

    def tag_session_slice(
        self, ids_no_eos: np.ndarray, c_lo: int, c_hi: int, mask_empty_args: bool = None
    ) -> np.ndarray:
        if mask_empty_args is None:
            mask_empty_args = self.mask_empty_args
        out_len = max(0, c_hi - c_lo)
        if out_len == 0:
            return np.zeros(0, dtype=np.uint8)
        n_ids = len(ids_no_eos)
        if not self.enabled or n_ids == 0:
            return np.full(out_len, 6, dtype=np.uint8)

        sh_positions = np.flatnonzero(ids_no_eos == self.sh_id)
        eots = np.flatnonzero(ids_no_eos == self.eot_id)
        if len(sh_positions) == 0:
            return np.full(out_len, 6, dtype=np.uint8)

        full_len = max(n_ids, c_hi)
        full_cat = np.zeros(full_len, dtype=np.uint8)
        pb = self.pb
        pb_lens = self.pb_lens
        eh = self.eh_id
        eot_ptr = 0

        for p in sh_positions:
            p = int(p)
            if p >= n_ids:
                break
            if self._match_role(ids_no_eos, p, self.asst_ids, eh):
                c_start = p + 2 + len(self.asst_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                if eot_ptr < len(eots):
                    q = int(eots[eot_ptr])
                    has_eot = True
                else:
                    q = n_ids - 1
                    has_eot = False
                if c_start > q:
                    continue

                body_end = q if has_eot else (q + 1)
                turn_len = q - c_start + 1
                loc_cat = np.full(turn_len, 4, dtype=np.uint8)

                if body_end > c_start:
                    body_ids = ids_no_eos[c_start:body_end]
                    skip = self.think_prefix(body_ids)
                    if skip:
                        loc_cat[:skip] = 3
                        body_ids = body_ids[skip:]
                    b_raw = b"".join(map(pb.__getitem__, body_ids.tolist()))
                    lens = pb_lens[body_ids]
                    ends = np.cumsum(lens, dtype=np.int64)

                    pos = 0
                    if not skip and b_raw.startswith(b"\n"):
                        pos = 1
                    if not skip and b_raw.startswith(b"<think>", pos):
                        mt = THINK_B.match(b_raw, pos)
                        pos = mt.end() if mt else len(b_raw)

                    body_cat = loc_cat[skip:skip + len(body_ids)]
                    if pos:
                        body_cat[:ends.searchsorted(pos, side="right")] = 3
                    for match in TOOL_B.finditer(b_raw, pos):
                        a, b = match.span(0)
                        i, j = ends.searchsorted((a, b), side="right")
                        body_cat[i:j] = 5
                    for match in ARGS_B.finditer(b_raw, pos):
                        a, b = match.span(1)
                        i, j = ends.searchsorted((a, b), side="right")
                        if mask_empty_args and match.group(1).strip() == b"{}":
                            body_cat[i:j] = 9
                        else:
                            body_cat[i:j] = 6
                    body_cat[lens == 0] = 4

                full_cat[c_start:q + 1] = loc_cat

            elif self._match_role(ids_no_eos, p, self.user_ids, eh):
                c_start = p + 2 + len(self.user_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
                if q >= c_start:
                    full_cat[c_start:q + 1] = 2

            elif self._match_role(ids_no_eos, p, self.sys_ids, eh):
                c_start = p + 2 + len(self.sys_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < c_start:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
                if q >= c_start:
                    full_cat[c_start:q + 1] = 1

        arg_pos = np.flatnonzero(full_cat[:n_ids] == 6)
        arg_pos = arg_pos[arg_pos >= 1]
        if len(arg_pos) > 0 and n_ids >= 2:
            ids64 = np.asarray(ids_no_eos, dtype=np.int64)
            canon_ids = self.canon_lut[ids64]
            bg_canon = (canon_ids[:-1] << 16) | canon_ids[1:]
            i_arg = arg_pos - 1

            arg_keys = bg_canon[i_arg]
            uniq_keys, inv_arg = np.unique(arg_keys, return_inverse=True)
            U = len(uniq_keys)

            last_i_arg = np.full(U, -1, dtype=np.int64)
            np.maximum.at(last_i_arg, inv_arg, i_arg)

            idx_c = np.searchsorted(uniq_keys, bg_canon)
            hit_c = (idx_c < U) & (uniq_keys[np.minimum(idx_c, U - 1)] == bg_canon)
            q_c = np.flatnonzero(hit_c)
            u_c = idx_c[q_c]

            first_q = np.full(U, n_ids + 1, dtype=np.int64)
            if len(q_c) > 0:
                np.minimum.at(first_q, u_c, q_c)

            is_copy = first_q[inv_arg] < i_arg
            full_cat[arg_pos[is_copy]] = 7

            occ_u = np.bincount(u_c, minlength=U)
            rare_u = occ_u <= 24
            src_tok_mask = np.zeros(n_ids, dtype=bool)
            if len(q_c) > 0:
                valid_qc = q_c[(q_c < last_i_arg[u_c]) & rare_u[u_c]]
                src_tok_mask[valid_qc] = True
                src_tok_mask[valid_qc + 1] = True
            cat_slice = full_cat[:n_ids]
            cat_slice[src_tok_mask & ((cat_slice == 0) | (cat_slice == 3))] = 8

        return full_cat[c_lo:c_hi].copy()


class ToolArgsTokenTagger(AtomicThinkMixin, _BaseToolArgsTagger):
    pass
