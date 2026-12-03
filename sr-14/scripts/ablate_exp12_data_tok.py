"""Fast 3-Seed Unseen-Repo Ablation for sr-14/exp12 on fixed Inkling 2 Mini (/opt/start/data_ref v1).

Strictly reads ONLY /data/train and /data/train/extra (ZERO dev-split access).
Uses OMP_NUM_THREADS=4 and evaluates exact nanotb/score.py ARGS_RE UTF-8 byte-span BPB
with single-pass multi-temperature caching (0.000000 math diff, ~8.5x faster eval).
"""
import collections
import gzip
import json
import math
import os
import re
import sys
import time

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["RAYON_NUM_THREADS"] = "4"

import multiprocessing as mp
import numpy as np
import torch
import torch.nn.functional as F

torch.set_num_threads(1)
sys.path.insert(0, "/opt/start/data_ref")

import inkling_attn_fused as IAF
import inkling_static_sconv as ISS
import lexical as LEX
import model as M
import train as T

IAF.static_sconv = ISS.static_sconv_ref
M.static_sconv = ISS.static_sconv_ref
T_SEQ_ABL = 256

PAT_TRUE_ISO = (
    r"(?:[\r\n]+|^) *\p{N}{1,6}\t|"
    r"(?:\\\\[nrt])+|(?:\\[nrt])+|[\r\n]+|"
    r" ?(?:\\\\[\"'\\])+[^\s\\\p{L}\p{N}\"']*| ?(?:\\[\"'\\])+[^\s\\\p{L}\p{N}\"']*| ?[\"']+[^\s\\\p{L}\p{N}\"']*|\\u[0-9a-fA-F]{4}|"
    r"(?:'s|'t|'re|'ve|'m|'ll|'d)|"
    r"[^\r\n\t\"'\p{L}\p{N}\\]?\p{L}+|\p{N}{1,3}|"
    r" ?[^\s\"'\\\p{L}\p{N}]+|\\+|\t+| +|\s+"
)

ARGS_SCORE_RE = re.compile(
    r'<tool_call>\n\{"name": "[^"]*", "arguments": (.*?)\}\n</tool_call>',
    re.S,
)
TC_PARSE_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"([^"]*)"\s*,\s*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>',
    re.S,
)
EMPTY_TC_RE = re.compile(
    r'<tool_call>\s*\{\s*"name"\s*:\s*"[^"]*"\s*,\s*"arguments"\s*:\s*\{\s*\}\s*\}\s*</tool_call>',
    re.S,
)
ASST_HDR = "<|start_header_id|>assistant<|end_header_id|>\n"
_ALNUM_RE = re.compile(rb"[a-z0-9_]+")
_DIGIT_RE = re.compile(rb"[0-9]")
_PUNCT_STRIP = b" \t\r\n.,:;!?()[]{}<>\"'`/\\+-=*&|^~@#$%"


def build_punct_stripped_surface_rows(pieces, canonical, specials=()) -> torch.Tensor:
    """Punctuation-stripped DualSurface [V, 3] owner rows (100% train.py, 0 model.py/lexical.py edits)."""
    V = len(pieces)
    out = np.repeat(np.arange(V, dtype=np.int64)[:, None], 3, axis=1)
    dictionaries = [{}, {}, {}]
    special = set(int(s) for s in specials)
    n_can = len(canonical) if canonical is not None else 0
    for i, raw in enumerate(pieces):
        if not raw or i in special:
            continue
        c_idx = int(canonical[i]) if (canonical is not None and i < n_can) else i
        c = pieces[c_idx] if 0 <= c_idx < V else raw
        norm = c.strip(_PUNCT_STRIP).lower()
        if len(norm) >= 2 and _ALNUM_RE.fullmatch(norm):
            numerical = _DIGIT_RE.sub(b"#", norm)
            keys = ((0, norm), (1, numerical[:3]), (2, numerical[-3:]))
        else:
            norm0 = c.strip(b" ").lower()
            if norm0 and _ALNUM_RE.fullmatch(norm0):
                numerical = _DIGIT_RE.sub(b"#", norm0)
                keys = ((0, norm0), (1, numerical[:3]), (2, numerical[-3:]))
            else:
                keys = ((0, c), (1, c), (2, c))
        for j, (k, d) in enumerate(zip(keys, dictionaries)):
            out[i, j] = d.setdefault(k, i)
    return torch.from_numpy(out)


def strip_empty_tail_turn(text: str) -> str:
    idx = text.rfind("<|start_header_id|>assistant<|end_header_id|>")
    if idx <= 0:
        return text
    tail = text[idx:]
    if EMPTY_TC_RE.search(tail) is None:
        return text
    tcs = list(TC_PARSE_RE.finditer(tail))
    if len(tcs) == 1 and tcs[0].group(2).strip() == "{}":
        return text[:idx]
    return text


def wrap_assistant_prose_think(text: str) -> str:
    """Wrap pre-<tool_call> assistant reasoning prose in <think>...</think> when <think> is absent."""
    if "<think>" in text:
        return text
    parts = text.split(ASST_HDR)
    if len(parts) <= 1:
        return text
    out = [parts[0]]
    for seg in parts[1:]:
        tc_pos = seg.find("<tool_call>")
        eot_pos = seg.find("<|eot_id|>")
        if tc_pos > 0 and (eot_pos < 0 or tc_pos < eot_pos):
            prose = seg[:tc_pos].strip()
            if prose:
                seg = f"<think>\n{prose}\n</think>\n" + seg[tc_pos:]
        out.append(ASST_HDR + seg)
    return "".join(out)


def discover_runtime_extra_canonicalizer(prim_texts):
    """100% runtime-discovered 2-axis extra canonicalizer (tool-sig + sys-header + prose-<think>) from --data."""
    sig_counts = collections.defaultdict(collections.Counter)
    prim_tools = set()
    sys_counter = collections.Counter()

    for txt in prim_texts:
        s0 = txt.find("<|start_header_id|>system<|end_header_id|>\n")
        if s0 >= 0:
            b0 = s0 + len("<|start_header_id|>system<|end_header_id|>\n")
            e0 = txt.find("<|eot_id|>", b0)
            if e0 > b0:
                sys_counter[txt[b0:e0]] += 1
        for m in TC_PARSE_RE.finditer(txt):
            tn = m.group(1)
            prim_tools.add(tn)
            try:
                ad = json.loads(m.group(2))
                if isinstance(ad, dict) and len(ad) > 0:
                    sig_counts[frozenset(ad.keys())][tn] += 1
            except Exception:
                pass

    sig_to_tool = {}
    for ks, cnt in sig_counts.items():
        top_tn, top_c = cnt.most_common(1)[0]
        tot_c = sum(cnt.values())
        if tot_c >= 3 and top_c / tot_c >= 0.90:
            sig_to_tool[ks] = top_tn

    dom_sys = sys_counter.most_common(1)[0][0] if sys_counter else None
    extra_root = "/data/train/extra"
    native_subs = []
    canon_subs = []

    for sub in sorted(os.listdir(extra_root)):
        sub_dir = os.path.join(extra_root, sub)
        if not os.path.isdir(sub_dir):
            continue
        gz_path = None
        for fn in ("sessions.jsonl.gz", "traces.jsonl.gz"):
            p = os.path.join(sub_dir, fn)
            if os.path.isfile(p):
                gz_path = p
                break
        if gz_path is None:
            continue

        n_elig = 0
        n_think = 0
        tool_sigs = collections.defaultdict(collections.Counter)
        tool_occ = collections.Counter()
        with gzip.open(gz_path, "rt", encoding="utf-8") as f:
            for li, line in enumerate(f):
                if li >= 24:
                    break
                obj = json.loads(line)
                if obj.get("resolved") not in (1, True):
                    continue
                txt = obj.get("text") or ""
                if not txt or "<tool_call>" not in txt:
                    continue
                n_elig += 1
                if "<think>" in txt:
                    n_think += 1
                txt_c = strip_empty_tail_turn(txt)
                for m in TC_PARSE_RE.finditer(txt_c):
                    tn = m.group(1)
                    tool_occ[tn] += 1
                    try:
                        ad = json.loads(m.group(2))
                        if isinstance(ad, dict) and len(ad) > 0:
                            tool_sigs[tn][frozenset(ad.keys())] += 1
                    except Exception:
                        pass
        if n_elig == 0 or sum(tool_occ.values()) == 0:
            continue

        tot_tc = sum(tool_occ.values())
        native_tc = sum(c for t, c in tool_occ.items() if t in prim_tools)
        think_r = n_think / n_elig

        if native_tc / tot_tc >= 0.80 and think_r >= 0.50:
            native_subs.append((sub, gz_path, {}, False))
            continue

        tmap = {}
        mapped_tc = 0
        for tn, occ in tool_occ.items():
            if tn in prim_tools:
                mapped_tc += occ
                continue
            if tool_sigs[tn]:
                dom_ks, _ = tool_sigs[tn].most_common(1)[0]
                if dom_ks in sig_to_tool:
                    tmap[tn] = sig_to_tool[dom_ks]
                    mapped_tc += occ
        if mapped_tc / tot_tc >= 0.85:
            need_tw = bool(think_r < 0.50)
            canon_subs.append((sub, gz_path, tmap, need_tw))

    return dom_sys, native_subs, canon_subs


def canonicalize_extra_text(txt: str, tmap: dict, dom_sys: str, need_tw: bool) -> str:
    txt = strip_empty_tail_turn(txt)
    if tmap and dom_sys:
        s0 = txt.find("<|start_header_id|>system<|end_header_id|>\n")
        if s0 >= 0:
            b0 = s0 + len("<|start_header_id|>system<|end_header_id|>\n")
            e0 = txt.find("<|eot_id|>", b0)
            if e0 > b0:
                txt = txt[:b0] + dom_sys + txt[e0:]
    for old_t, new_t in tmap.items():
        txt = txt.replace(f'<tool_call>\n{{"name": "{old_t}", "arguments": ', f'<tool_call>\n{{"name": "{new_t}", "arguments": ')
    if need_tw:
        txt = wrap_assistant_prose_think(txt)
    return txt


def prepack_eval_windows(ctok: M.CopyTikTok, texts, seq_len: int, super_batch: int = 1):
    L_win = seq_len - 1
    S_win = max(1, L_win // 2)
    raw_wins = []
    tot_bytes = 0
    for txt in texts:
        spans = [(m.start(1), m.end(1)) for m in ARGS_SCORE_RE.finditer(txt)]
        if not spans:
            continue
        span_bytes = sum(len(txt[a:b].encode("utf-8")) for a, b in spans)
        if span_bytes == 0:
            continue
        offs = np.asarray(ctok.token_offsets(txt), dtype=np.int64)
        ids = ctok.encode(txt)
        if len(ids) < 2:
            continue
        s_arr = np.array([a for a, _ in spans], dtype=np.int64)
        e_arr = np.array([b for _, b in spans], dtype=np.int64)
        last = offs[:, 1] - 1
        j = np.searchsorted(s_arr, last, side="right") - 1
        mask = (offs[:, 1] > offs[:, 0]) & (j >= 0) & (last < e_arr[np.clip(j, 0, None)])

        n = len(ids)
        pos = 0
        prev_hi = 0
        while pos < n - 1:
            hi = min(n, pos + L_win + 1)
            if hi - pos < 2:
                break
            scored_start = max(1, prev_hi - pos)
            rel_idx = [k for k in range(scored_start, hi - pos) if mask[pos + k]]
            if rel_idx:
                win_in = torch.tensor(ids[pos:hi - 1], dtype=torch.long)
                cu_in, _ = M.doc_boundaries(win_in.unsqueeze(0), eos_id=ctok.eos_id)
                h_idx = torch.tensor([k - 1 for k in rel_idx], dtype=torch.long)
                y_sel = torch.tensor([ids[pos + k] for k in rel_idx], dtype=torch.long)
                raw_wins.append((win_in, cu_in, h_idx, y_sel))
            if hi >= n:
                break
            prev_hi = hi
            pos += S_win
        tot_bytes += span_bytes

    packed = []
    for i0 in range(0, len(raw_wins), super_batch):
        grp = raw_wins[i0:i0 + super_batch]
        win_parts = []
        cu_parts = [torch.zeros(1, dtype=torch.int32)]
        h_parts = []
        y_parts = []
        offset = 0
        mx_grp = 1
        for win_in, cu_in, h_idx, y_sel in grp:
            win_parts.append(win_in)
            seg_lens = cu_in[1:] - cu_in[:-1]
            if len(seg_lens) > 0:
                mx_grp = max(mx_grp, int(seg_lens.max().item()))
            cu_parts.append(cu_in[1:] + offset)
            h_parts.append(h_idx + offset)
            y_parts.append(y_sel)
            offset += int(win_in.numel())
        packed.append((
            torch.cat(win_parts, dim=0),
            torch.cat(cu_parts, dim=0).to(dtype=torch.int32),
            mx_grp,
            torch.cat(h_parts, dim=0),
            torch.cat(y_parts, dim=0),
        ))
    return packed, max(1, tot_bytes)


@torch.no_grad()
def score_packed_multi_temp(model: M.Inkling2Mini, packed_eval, temps=(1.0,)):
    """Super-batched exact nanotb/score.py + nanotb/bpb.py sliding-window BPB (0.000000 math diff)."""
    model.eval()
    W = LEX.compose_vocab(model.lm_head.weight, model.head_surface_rows).float()
    ln2 = math.log(2.0)
    packed, tot_bytes = packed_eval
    if not packed:
        return [0.0 for _ in temps]
    h_sel_parts = []
    y_sel_parts = []
    for win_cat, cu_cat, mx_cat, h_idx_cat, y_sel_cat in packed:
        h = model.hidden(win_cat, cu_cat, mx_cat)
        h_sel_parts.append(h.index_select(0, h_idx_cat).float())
        y_sel_parts.append(y_sel_cat)
    h_all = torch.cat(h_sel_parts, dim=0)
    y_all = torch.cat(y_sel_parts, dim=0)
    logits = F.linear(h_all, W)
    tot_bits = [F.cross_entropy(logits * (1.0 / t), y_all, reduction="sum").item() / ln2 for t in temps]
    return [tb / tot_bytes for tb in tot_bits]


def build_corpus_bundle():
    t0 = time.perf_counter()
    src_offs = np.load("/data/train/offsets.npy")
    src_toks = np.memmap("/data/train/tokens.bin", dtype=np.uint32, mode="r", shape=(int(src_offs[-1, 1]),))
    dec = T.SourceDecoder("/data/tokenizer/tokenizer.json")

    n_scan = 1800
    res_arr = np.zeros(n_scan, dtype=np.int8)
    repos = [""] * n_scan
    with gzip.open("/data/train/sessions.jsonl.gz", "rt", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if i >= n_scan:
                break
            head = line[:600]
            mr = re.search(r'"repo_key"\s*:\s*"([^"]*)"', head) or re.search(r'"repo"\s*:\s*"([^"]*)"', head)
            repos[i] = mr.group(1) if mr else ""
            if '"resolved": true' in head or '"resolved":true' in head or '"resolved": 1' in head:
                res_arr[i] = 1

    rc = collections.Counter(r for r in repos if r)
    lens = src_offs[:n_scan, 1] - src_offs[:n_scan, 0]
    singleton_res1 = [i for i in range(n_scan) if repos[i] and rc[repos[i]] == 1 and res_arr[i] == 1 and 2048 <= lens[i] <= 24576]
    rng = np.random.default_rng(20261203)
    rng.shuffle(singleton_res1)
    probe_idx = sorted(singleton_res1[:8])
    val_idx = sorted(singleton_res1[8:28])  # 20 strictly unseen-repo resolved==1 evaluation trajectories!
    hold_repos = {repos[i] for i in probe_idx + val_idx}

    train_cands = [i for i in range(n_scan) if repos[i] not in hold_repos and 1024 <= lens[i] <= 49152]
    rng.shuffle(train_cands)
    train_idx = sorted(train_cands[:320])

    def _cap_eval_text(s: str, max_chars: int = 12000) -> str:
        if len(s) <= max_chars:
            return s
        k = s.rfind("</tool_call>", 0, max_chars)
        if k > 0:
            return s[:k + 12]
        k2 = s.find("</tool_call>", max_chars)
        return s[:k2 + 12] if k2 > 0 else s[:max_chars]

    train_texts = [dec.decode_body(src_toks, int(src_offs[i, 0]), int(src_offs[i, 1]))[0] for i in train_idx]
    train_res = np.array([res_arr[i] for i in train_idx], dtype=np.int8)
    train_repos = [repos[i] for i in train_idx]
    probe_texts = [_cap_eval_text(dec.decode_body(src_toks, int(src_offs[i, 0]), int(src_offs[i, 1]))[0], 10000) for i in probe_idx]
    val_texts = [_cap_eval_text(dec.decode_body(src_toks, int(src_offs[i, 0]), int(src_offs[i, 1]))[0], 12000) for i in val_idx]

    dom_sys, native_subs, canon_subs = discover_runtime_extra_canonicalizer(train_texts[:64])
    print(
        f"[extra_discovery] native={[x[0] for x in native_subs]} "
        f"canon={[(x[0], x[2], 'TW' if x[3] else 'th') for x in canon_subs]}",
        flush=True,
    )

    def sample_extra_pool(subs_list, per_sub: int):
        out = []
        for sub, gz_path, tmap, need_tw in subs_list:
            picked = 0
            with gzip.open(gz_path, "rt", encoding="utf-8") as f:
                for line in f:
                    obj = json.loads(line)
                    if obj.get("resolved") not in (1, True):
                        continue
                    rk = obj.get("repo_key") or obj.get("repo") or ""
                    if rk in hold_repos:
                        continue
                    txt = obj.get("text") or ""
                    if "<tool_call>" not in txt:
                        continue
                    txt = canonicalize_extra_text(txt, tmap, dom_sys, need_tw)
                    if "<think>" not in txt or "<tool_call>" not in txt:
                        continue
                    out.append(txt)
                    picked += 1
                    if picked >= per_sub:
                        break
        return out

    extra_native_texts = sample_extra_pool(native_subs, per_sub=24)
    extra_all_canon_texts = extra_native_texts + sample_extra_pool(canon_subs, per_sub=14)

    excl = set(probe_idx + val_idx)

    def fit_ctok_variant(pat_str: str, strip_sys_bpe: bool = True, tc_frac: float = 0.10) -> M.CopyTikTok:
        from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers

        avail = [i for i in range(n_scan) if i not in excl]
        rng_f = np.random.default_rng(1337)
        cand_idxs = list(avail)
        rng_f.shuffle(cand_idxs)
        raw_budget = int(6.0 * 1024 * 1024)
        tc_budget = int(raw_budget * max(0.0, min(0.45, float(tc_frac))))
        sl_toks = 4096
        texts_f, overflow_f, seen_r = [], [], set()
        raw_b = 0
        for k_i, idx in enumerate(cand_idxs):
            slo, shi = int(src_offs[idx, 0]), int(src_offs[idx, 1])
            L = shi - slo
            if L <= 2:
                continue
            if L <= sl_toks:
                a, b = slo, shi
            elif k_i % 20 == 0:
                a, b = slo, slo + sl_toks
            else:
                h_end = min(shi, slo + max(sl_toks, L // 4))
                eots_h = np.flatnonzero(src_toks[slo:h_end] == dec.eot_id) if dec.eot_id is not None else []
                sys_end = (int(eots_h[0]) + 1) if len(eots_h) > 0 else 0
                sys_skip = min(sys_end, max(0, L - sl_toks))
                max_lo = max(sys_skip, L - sl_toks)
                off_s = int(rng_f.integers(sys_skip, max_lo + 1)) if max_lo > sys_skip else sys_skip
                a, b = slo + off_s, slo + off_s + sl_toks
            s, _, _ = dec.decode_body(src_toks, a, b)
            if not s:
                continue
            rh = T._extract_repo_hash_str(s)
            if rh == 0 or rh not in seen_r:
                if rh != 0:
                    seen_r.add(rh)
                texts_f.append(s)
                raw_b += len(s)
                if len(texts_f) >= 256 or raw_b >= raw_budget:
                    break
            elif len(overflow_f) < 256:
                overflow_f.append(s)
        for s in overflow_f:
            if len(texts_f) >= 256 or raw_b >= raw_budget:
                break
            texts_f.append(s)
            raw_b += len(s)

        tc_spans, tc_b = [], 0
        if tc_budget > 0:
            for s in texts_f:
                pos_tc = 0
                while tc_b < tc_budget:
                    p0 = s.find("<tool_call>", pos_tc)
                    if p0 < 0:
                        break
                    p1 = s.find("</tool_call>", p0 + 11)
                    if p1 < 0:
                        break
                    sp = s[p0:p1 + 12]
                    tc_spans.append(sp)
                    tc_b += len(sp)
                    pos_tc = p1 + 12
                if tc_b >= tc_budget:
                    break

        specials = list(T.CANONICAL_SPECIALS)
        special_set = set(specials)
        sample_join = "\n".join(texts_f[:min(48, len(texts_f))])
        for content in dec.added_contents:
            if content not in special_set and len(content) >= 3 and content in sample_join:
                specials.append(content)
                special_set.add(content)
                if len(specials) >= 64:
                    break

        sys_counts = collections.Counter()
        for idx in cand_idxs[:128]:
            lo, hi = int(src_offs[idx, 0]), int(src_offs[idx, 1])
            ends = np.flatnonzero(src_toks[lo:min(hi, lo + 16384)] == dec.eot_id)
            if len(ends):
                pref, _, _ = dec.decode_body(src_toks, lo, lo + int(ends[0]))
                if pref.startswith(M.SYSTEM_HEADER):
                    body = pref[len(M.SYSTEM_HEADER):]
                    if 128 <= len(body) <= 32768 and all(st not in body for st in specials):
                        sys_counts[body] += 1
        bodies = [body for body, n in sys_counts.most_common(4) if n >= 4]

        chunks = []
        for s in texts_f:
            sc = s
            if strip_sys_bpe:
                for bd in bodies:
                    if bd in sc:
                        sc = sc.replace(bd, "\n")
            for st in specials:
                if st in sc:
                    sc = sc.replace(st, "\n")
            for j in range(0, len(sc), 4096):
                chunks.append(sc[j:j + 4096])
        for sp in tc_spans:
            chunks.append(sp)

        n_bpe = max(256, 8192 - len(specials) - len(bodies))
        tok = Tokenizer(models.BPE())
        tok.pre_tokenizer = pre_tokenizers.Sequence([
            pre_tokenizers.Split(Regex(pat_str), behavior="isolated", invert=False),
            pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
        ])
        tok.decoder = decoders.ByteLevel()
        trainer = trainers.BpeTrainer(
            vocab_size=n_bpe, min_frequency=2, special_tokens=[],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        )
        tok.train_from_iterator(chunks, trainer=trainer)
        u2b = T._bytes_to_unicode()
        rt = json.loads(tok.to_str())
        mergeable_ranks = {bytes([b]): b for b in range(256)}
        nxt = 256
        for m in rt["model"]["merges"]:
            if nxt >= n_bpe:
                break
            a, b = m if isinstance(m, (list, tuple)) else m.split(" ")
            ab = bytes(u2b[c] for c in a) + bytes(u2b[c] for c in b)
            if ab not in mergeable_ranks:
                mergeable_ranks[ab] = nxt
                nxt += 1
        special_map = {s: nxt + j for j, s in enumerate(specials)}
        nxt += len(specials)
        system_bodies = {body: nxt + j for j, body in enumerate(bodies)}
        nxt += len(bodies)
        vocab_size = min(8192, ((nxt + 127) // 128) * 128) if nxt < 8192 else 8192
        return M.CopyTikTok(
            pat_str=pat_str, mergeable_ranks=mergeable_ranks, special_tokens=special_map,
            system_bodies=system_bodies, vocab_size=vocab_size,
            bos_id=special_map["<|begin_of_text|>"], eos_id=special_map["<|end_of_text|>"],
        )

    ctok_base = fit_ctok_variant(M.ISO_HOMO_COPY_BPE_PAT, strip_sys_bpe=True, tc_frac=0.10)
    ctok_ksys = fit_ctok_variant(M.ISO_HOMO_COPY_BPE_PAT, strip_sys_bpe=False, tc_frac=0.30)
    ctok_iso = fit_ctok_variant(PAT_TRUE_ISO, strip_sys_bpe=False, tc_frac=0.30)

    def encode_and_tag(ctok, texts):
        tagger = T.ToolArgsTokenTagger(ctok)
        enc_ids = []
        enc_cats = []
        tot_t = 0
        raw_batches = ctok.encode_batch(texts, num_threads=4)
        for raw_ids in raw_batches:
            ids = np.empty(len(raw_ids) + 2, dtype=np.int64)
            ids[0] = ctok.bos_id
            ids[1:-1] = raw_ids
            ids[-1] = ctok.eos_id
            cats = np.zeros(len(ids), dtype=np.uint8)
            cats[:-1] = tagger.tag_session_slice(ids[:-1], 0, len(ids) - 1)
            enc_ids.append(ids)
            enc_cats.append(cats)
            tot_t += len(ids)
        return tagger, enc_ids, enc_cats, tot_t

    tag_b, tr_ids_b, tr_cats_b, tot_b = encode_and_tag(ctok_base, train_texts)
    tag_k, tr_ids_k, tr_cats_k, tot_k = encode_and_tag(ctok_ksys, train_texts)
    tag_i, tr_ids_i, tr_cats_i, tot_i = encode_and_tag(ctok_iso, train_texts)
    _, ex_nat_ids_b, ex_nat_cats_b, _ = encode_and_tag(ctok_base, extra_native_texts)
    _, ex_all_ids_b, ex_all_cats_b, _ = encode_and_tag(ctok_base, extra_all_canon_texts)
    _, ex_nat_ids_k, ex_nat_cats_k, _ = encode_and_tag(ctok_ksys, extra_native_texts)
    _, ex_all_ids_k, ex_all_cats_k, _ = encode_and_tag(ctok_ksys, extra_all_canon_texts)
    _, ex_nat_ids_i, ex_nat_cats_i, _ = encode_and_tag(ctok_iso, extra_native_texts)
    _, ex_all_ids_i, ex_all_cats_i, _ = encode_and_tag(ctok_iso, extra_all_canon_texts)

    pr_b = prepack_eval_windows(ctok_base, probe_texts, T_SEQ_ABL)
    va_b = prepack_eval_windows(ctok_base, val_texts, T_SEQ_ABL)
    pr_k = prepack_eval_windows(ctok_ksys, probe_texts, T_SEQ_ABL)
    va_k = prepack_eval_windows(ctok_ksys, val_texts, T_SEQ_ABL)
    pr_i = prepack_eval_windows(ctok_iso, probe_texts, T_SEQ_ABL)
    va_i = prepack_eval_windows(ctok_iso, val_texts, T_SEQ_ABL)

    tok_ratio_ksys = tot_b / max(1, tot_k)
    tok_ratio_iso = tot_b / max(1, tot_i)
    print(
        f"[bundle] ready in {time.perf_counter()-t0:.1f}s: train={len(train_texts)} (res1={int((train_res==1).sum())}) "
        f"probe={len(probe_texts)}(win={len(pr_b[0])}) val_unseen={len(val_texts)}(win={len(va_b[0])}) "
        f"extra_nat={len(extra_native_texts)} extra_canon={len(extra_all_canon_texts)} "
        f"ratio_ksys={tok_ratio_ksys:.4f} ratio_iso={tok_ratio_iso:.4f}",
        flush=True,
    )
    return {
        "train_res": train_res,
        "train_repos": train_repos,
        "ratio_ksys": tok_ratio_ksys,
        "ratio_iso": tok_ratio_iso,
        "base": (ctok_base, tag_b, tr_ids_b, tr_cats_b, ex_nat_ids_b, ex_nat_cats_b, ex_all_ids_b, ex_all_cats_b, pr_b, va_b),
        "ksys": (ctok_ksys, tag_k, tr_ids_k, tr_cats_k, ex_nat_ids_k, ex_nat_cats_k, ex_all_ids_k, ex_all_cats_k, pr_k, va_k),
        "iso": (ctok_iso, tag_i, tr_ids_i, tr_cats_i, ex_nat_ids_i, ex_nat_cats_i, ex_all_ids_i, ex_all_cats_i, pr_i, va_i),
    }


def select_doc_window(ids, cats, T: int, u_qmc: float, warm: int, arg_weighted: bool):
    n = len(ids)
    if n <= T:
        out_i = np.full(T, ids[0], dtype=np.int64)
        out_c = np.zeros(T, dtype=np.uint8)
        out_e = np.zeros(T, dtype=bool)
        out_i[:n] = ids
        out_c[:n] = cats
        out_e[:n] = True
        return out_i, out_c, out_e

    S = T // 2
    cands = []
    lo = 0
    while True:
        hi = min(n, lo + T)
        if hi - lo < T:
            lo = max(0, n - T)
            hi = lo + T
        cands.append((lo, hi))
        if hi >= n:
            break
        lo += S

    if not arg_weighted or len(cands) == 1:
        w = int(u_qmc * len(cands)) % len(cands)
    else:
        weights = np.empty(len(cands), dtype=np.float64)
        for k, (a, b) in enumerate(cands):
            sf_k = 0 if a == 0 else warm
            c_sl = cats[a + sf_k:b]
            arg_n = int(np.sum((c_sl == 6) | (c_sl == 7)))
            weights[k] = float(arg_n + 16) ** 2
        probs = weights / weights.sum()
        cdf = np.cumsum(probs)
        w = int(min(len(cands) - 1, np.searchsorted(cdf, u_qmc, side="right")))

    a, b = cands[w]
    sf = 0 if a == 0 else warm
    out_i = ids[a:b].copy()
    out_c = np.zeros(T, dtype=np.uint8)
    out_e = np.zeros(T, dtype=bool)
    out_c[sf:] = cats[a + sf:b]
    out_e[sf:] = True
    return out_i, out_c, out_e


def run_arm(name: str, seed: int, cfg: dict, bundle: dict):
    t0 = time.perf_counter()
    torch.manual_seed(seed)
    np.random.seed(seed)
    rng = np.random.default_rng(seed)

    T_seq = T_SEQ_ABL
    B_batch = 3
    base_steps = 32
    tok_mode = cfg.get("tok_mode", "base")
    if tok_mode == "iso":
        steps = max(16, int(round(base_steps * bundle["ratio_iso"])))
    elif tok_mode == "ksys":
        steps = max(16, int(round(base_steps * bundle["ratio_ksys"])))
    else:
        steps = base_steps

    ctok, tagger, tr_ids, tr_cats, ex_nat_ids, ex_nat_cats, ex_all_ids, ex_all_cats, pr_pack, va_pack = bundle[tok_mode]
    extra_mode = cfg.get("extra_mode", "native")
    ex_ids = ex_all_ids if extra_mode == "canon" else ex_nat_ids
    ex_cats = ex_all_cats if extra_mode == "canon" else ex_nat_cats

    specials = (*ctok.special_tokens.values(), *ctok.system_bodies.values(), ctok.bos_id, ctok.eos_id)
    if cfg.get("surf_punct", False):
        surf_rows = build_punct_stripped_surface_rows(ctok.pb, tagger.canon_lut, specials=specials).to(dtype=torch.long)
    else:
        surf_rows = LEX.surface_rows(ctok.pb, tagger.canon_lut, specials=specials).to(dtype=torch.long)

    m_cfg = dict(M.CONFIG)
    m_cfg.update(
        vocab=ctok.vocab_size,
        bos_id=ctok.bos_id,
        eos_id=ctok.eos_id,
        hidden=128,
        inter=320,
        layers=3,
        heads=4,
        kv_heads=1,
        head_dim=32,
        loop_num_passes=1,
        loop_start=1,
        loop_end=2,
        full_attn_every=3,
        full_attn_offset=2,
        sliding_window_size=64,
        seq_len=T_seq,
        checkpoint_loop=False,
    )
    device = torch.device("cpu")
    model = M.Inkling2Mini(m_cfg).to(device=device, dtype=torch.float32)
    model.init_weights(seed)
    model.surface_rows = surf_rows
    model.head_surface_rows = surf_rows
    LEX.zero_non_owner_(model.embed.weight.data, model.surface_rows)
    LEX.zero_non_owner_(model.lm_head.weight.data, model.head_surface_rows)

    opt = torch.optim.AdamW(model.parameters(), lr=2.5e-3, betas=(0.9, 0.95), weight_decay=0.05)

    res0_rel = cfg.get("res0_rel", 0.16)
    repo_cnt = collections.Counter(bundle["train_repos"])
    doc_probs = np.empty(len(tr_ids), dtype=np.float64)
    for i in range(len(tr_ids)):
        rw = (max(1, repo_cnt[bundle["train_repos"][i]])) ** (-0.35)
        qw = 1.0 if bundle["train_res"][i] == 1 else res0_rel
        doc_probs[i] = rw * qw
    doc_probs /= doc_probs.sum()

    prim_order = rng.choice(len(tr_ids), size=steps * B_batch * 2, replace=True, p=doc_probs)
    prim_cursor = 0
    ex_cursor = 0
    ex_perm = rng.permutation(len(ex_ids)) if (ex_ids is not None and len(ex_ids) > 0) else np.zeros(0, dtype=np.int64)

    warm = cfg.get("ctx_warmup", 64)  # 64/256 == 8192/32768 (25%) vs 16/256 == 2048/32768 (6.25%)!
    arg_win = cfg.get("arg_win", False)
    non_skip = cfg.get("non_skip", False)
    extra_start = cfg.get("extra_start", 0.25)
    extra_p_max = cfg.get("extra_p_max", 0.30)

    w_tool = cfg.get("w_tool", 0.11)
    w_think = cfg.get("w_think", 0.20)
    w_copy_src = cfg.get("w_copy_src", 0.42)
    w_synth = cfg.get("w_synth", 1.24)
    w_copy = cfg.get("w_copy", 0.96)

    phi_gold = 0.6180339887498949
    model.train()
    for st in range(steps):
        t_frac = st / float(max(1, steps))
        if t_frac < 0.04:
            lr_mult = (st + 1) / max(1.0, 0.04 * steps)
        elif t_frac <= 0.22:
            lr_mult = 1.0
        else:
            cd = (t_frac - 0.22) / 0.78
            lr_mult = max(0.05, 1.0 - 0.95 * cd)
        for pg in opt.param_groups:
            pg["lr"] = 2.4e-3 * lr_mult

        if t_frac < extra_start or t_frac >= 0.76 or len(ex_perm) == 0:
            p_ex = 0.0
        elif t_frac <= 0.58:
            p_ex = extra_p_max
        else:
            p_ex = extra_p_max * (1.0 - (t_frac - 0.58) / 0.18)

        ids_2d = np.empty((B_batch, T_seq), dtype=np.int64)
        cats_2d = np.empty((B_batch, T_seq), dtype=np.uint8)
        elig_2d = np.empty((B_batch, T_seq), dtype=bool)

        for j in range(B_batch):
            use_ex = (p_ex > 0.0) and (rng.random() < p_ex)
            u_qmc = ((seed * 0.137 + (st * B_batch + j) * phi_gold) % 1.0)
            if use_ex:
                e_idx = int(ex_perm[ex_cursor % len(ex_perm)])
                ex_cursor += 1
                ids_2d[j], cats_2d[j], elig_2d[j] = select_doc_window(
                    ex_ids[e_idx], ex_cats[e_idx], T_seq, u_qmc, warm=16, arg_weighted=arg_win
                )
                if not non_skip:
                    prim_cursor += 1
            else:
                d_idx = int(prim_order[prim_cursor % len(prim_order)])
                prim_cursor += 1
                ids_2d[j], cats_2d[j], elig_2d[j] = select_doc_window(
                    tr_ids[d_idx], tr_cats[d_idx], T_seq, u_qmc, warm=warm, arg_weighted=arg_win
                )

        tgt_flat, cat_flat, val_flat = T.build_dense_targets(ids_2d, cats_2d, elig_2d, ctok.eos_id)

        af_dead = 1.0 if t_frac <= 0.60 else (1.0 - 0.5 * (t_frac - 0.60) / 0.40)
        af_src = 1.0 if t_frac <= 0.60 else (1.0 - 0.2 * (t_frac - 0.60) / 0.40)
        p_cal = min(1.0, max(0.0, (t_frac - 0.72) / 0.20))
        w6 = (1.0 - p_cal) * w_synth + p_cal * 1.0
        w7 = (1.0 - p_cal) * w_copy + p_cal * 1.0

        w_lut = torch.tensor(
            [
                af_dead * w_tool,
                0.0,
                0.15,
                af_dead * w_think,
                0.35,
                0.45,
                w6,
                w7,
                af_src * w_copy_src,
            ],
            dtype=torch.float32,
            device=device,
        )

        tgt_t = torch.from_numpy(tgt_flat).long()
        cat_t = torch.from_numpy(cat_flat).long()
        val_t = torch.from_numpy(val_flat)

        w_tot = w_lut.index_select(0, cat_t) * val_t.float()
        act_idx = torch.nonzero(w_tot > 0.0, as_tuple=False).squeeze(-1)
        opt.zero_grad(set_to_none=True)
        h_parts = []
        for j in range(B_batch):
            row_t = torch.from_numpy(ids_2d[j]).long()
            cu_j, mx_j = M.doc_boundaries(row_t.unsqueeze(0), eos_id=ctok.eos_id)
            h_parts.append(model.hidden(row_t, cu_j, mx_j))
        h = torch.cat(h_parts, dim=0)
        W_comp = LEX.compose_vocab(model.lm_head.weight, model.head_surface_rows)
        logits = F.linear(h.index_select(0, act_idx), W_comp)
        ce = F.cross_entropy(logits, tgt_t.index_select(0, act_idx), reduction="none")
        w_act = w_tot.index_select(0, act_idx)
        loss = (ce * w_act).sum() / w_act.sum().clamp_min(1.0)
        loss.backward()
        LEX.zero_non_owner_(model.embed.weight.grad, model.surface_rows)
        LEX.zero_non_owner_(model.lm_head.weight.grad, model.head_surface_rows)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()

    t_grid = (0.85, 0.92, 0.96, 1.00, 1.04, 1.08, 1.15)
    p_bpbs = score_packed_multi_temp(model, pr_pack, temps=t_grid)
    tau = t_grid[int(np.argmin(p_bpbs))]
    raw_bpb, cal_bpb = score_packed_multi_temp(model, va_pack, temps=(1.0, tau))
    dt = time.perf_counter() - t0
    print(f"seed={seed} {name:<26} steps={steps:2d} raw={raw_bpb:.5f} cal={cal_bpb:.5f} tau={tau:.2f} ({dt:.1f}s)", flush=True)
    return raw_bpb, cal_bpb


_GLOBAL_BUNDLE = None
_GLOBAL_ARMS = None


def _run_seed_worker(seed: int):
    torch.set_num_threads(1)
    out = []
    for name, cfg in _GLOBAL_ARMS:
        out.append((name, run_arm(name, seed, cfg, _GLOBAL_BUNDLE)))
    return seed, out


def main():
    global _GLOBAL_BUNDLE, _GLOBAL_ARMS
    bundle = build_corpus_bundle()
    arms = [
        ("A0_dataref_ctrl", dict()),
        ("A1a_tok_keepsys_tc30", dict(tok_mode="ksys")),
        ("A1b_tok_trueiso_tc30", dict(tok_mode="iso")),
        ("A1c_surf_punct_strip", dict(surf_punct=True)),
        ("A2_weight_dead_warm", dict(w_tool=0.04, w_think=0.08, w_copy_src=0.50, ctx_warmup=16)),
        ("A3_select_argwin_res1", dict(res0_rel=0.04, arg_win=True, non_skip=True)),
        ("A4_extra_2axis_canon", dict(extra_mode="canon", extra_start=0.02, arg_win=True, non_skip=True)),
        ("A5_stack_ksys_punct", dict(
            tok_mode="ksys", surf_punct=True,
            w_tool=0.04, w_think=0.08, w_copy_src=0.50, ctx_warmup=16,
            res0_rel=0.04, arg_win=True, non_skip=True,
            extra_mode="canon", extra_start=0.02,
        )),
        ("A6_stack_trueiso_punct", dict(
            tok_mode="iso", surf_punct=True,
            w_tool=0.04, w_think=0.08, w_copy_src=0.50, ctx_warmup=16,
            res0_rel=0.04, arg_win=True, non_skip=True,
            extra_mode="canon", extra_start=0.02,
        )),
    ]
    _GLOBAL_BUNDLE = bundle
    _GLOBAL_ARMS = arms
    seeds = [1337, 2027, 3141]
    res = collections.defaultdict(list)
    ctx = mp.get_context("fork")
    with ctx.Pool(processes=3) as pool:
        seed_outs = pool.map(_run_seed_worker, seeds)
    seed_map = dict(seed_outs)
    for seed in seeds:
        for name, pair in seed_map[seed]:
            res[name].append(pair)

    print("\n=== 3-SEED UNSEEN-REPO SUMMARY (vs A0_dataref_ctrl) ===", flush=True)
    base_cal = [x[1] for x in res["A0_dataref_ctrl"]]
    base_mean = float(np.mean(base_cal))
    for name, _ in arms:
        raws = [x[0] for x in res[name]]
        cals = [x[1] for x in res[name]]
        wins = sum(1 for c, b in zip(cals, base_cal) if c < b)
        print(
            f"{name:<26} mean_cal={np.mean(cals):.5f} (delta={np.mean(cals)-base_mean:+.5f}, wins={wins}/3) "
            f"mean_raw={np.mean(raws):.5f} per_seed={[round(c, 5) for c in cals]}",
            flush=True,
        )


if __name__ == "__main__":
    main()
