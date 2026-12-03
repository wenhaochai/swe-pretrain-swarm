"""TRAIN-only first-stage coverage audit for issue #9b5c8b1.

Compares stock sequential vs 1-span-per-text round-robin complete `<tool_call>...</tool_call>` span selection
inside `fit_copy_tokenizer` on pinned stock slices at production v2 fit budgets (`V=32768`, `fit_docs=2800`,
`slice_toks=4096`, `max_mb=48.0`, `tc_frac=0.10`) across seeds 42 and 142, excluding all sessions belonging to
both disjoint 96-session held-out repository panels (matched on `repo`, `repo_key`, and canonical repo key).
Stops if the >=3x unique-fit-text `tc_spans` coverage gate fails on either seed; otherwise reports readiness for follow-up.
"""
from collections import Counter
import gzip
import json
from pathlib import Path
import re
import sys
import time

import numpy as np

RECIPE_DIR = Path(__file__).resolve().parents[1] / "data-v2-control15" / "recipe"
sys.path.insert(0, str(RECIPE_DIR))
sys.path.insert(0, "/task")

import extra_stream as ES  # noqa: E402
import train as tr  # noqa: E402
from nanotb import score  # noqa: E402

TRAIN_DIR = "/data/train"
SRC_TOK_PATH = "/data/tokenizer/tokenizer.json"
SEEDS = (42, 142)
PANEL_SIZE = 96
PANEL_RNG_SEED = 95281

# Production v2 CLI defaults (`sr-52/data-v2-control15/recipe/train.py` lines 219-223, 2848-2868)
TARGET_VOCAB = 32768
FIT_DOCS = 2800
SLICE_TOKS = 4096
MAX_MB = 48.0
TC_FRAC = 0.10

_RE_RES = re.compile(rb'"resolved"\s*:\s*(true|false|1|0|null)')
_RE_REPO = re.compile(rb'"repo"\s*:\s*"([^"]*)"')
_RE_RKEY = re.compile(rb'"repo_key"\s*:\s*"([^"]*)"')
_INVALID_KEYS = {"", "null", "none", "unknown", "n/a"}


def _norm_key(val: str) -> str:
    return (val or "").casefold().strip().rstrip("/")


def scan_train_headers(sessions_gz: str, expected_n: int):
    """Stream `/data/train/sessions.jsonl.gz` once in memory; extract resolved, repo, and repo_key."""
    headers = []

    def _consume_stream(read_chunk):
        need_hdr = True
        hdr_buf = bytearray()
        full_buf = None
        while True:
            chunk = read_chunk()
            if not chunk:
                break
            pos = 0
            clen = len(chunk)
            while pos < clen:
                nl = chunk.find(b"\n", pos)
                if full_buf is not None:
                    if nl >= 0:
                        full_buf.extend(chunk[pos:nl])
                        headers.append(bytes(full_buf))
                        full_buf = None
                        need_hdr = True
                        pos = nl + 1
                    else:
                        full_buf.extend(chunk[pos:clen])
                        break
                elif need_hdr:
                    if nl >= 0:
                        rem = 2048 - len(hdr_buf)
                        if rem > 0:
                            hdr_buf.extend(chunk[pos : min(nl, pos + rem)])
                        headers.append(bytes(hdr_buf))
                        hdr_buf.clear()
                        pos = nl + 1
                    else:
                        rem = 2048 - len(hdr_buf)
                        if rem > 0:
                            hdr_buf.extend(chunk[pos : min(clen, pos + rem)])
                        if len(hdr_buf) >= 2048:
                            if b'"text":' in hdr_buf:
                                need_hdr = False
                            else:
                                full_buf = bytearray(hdr_buf)
                                hdr_buf.clear()
                        break
                else:
                    if nl >= 0:
                        headers.append(bytes(hdr_buf))
                        hdr_buf.clear()
                        need_hdr = True
                        pos = nl + 1
                    else:
                        break
        if full_buf is not None and full_buf:
            headers.append(bytes(full_buf))
        elif hdr_buf:
            headers.append(bytes(hdr_buf))

    try:
        import pyarrow as pa

        with pa.input_stream(sessions_gz, compression="gzip", buffer_size=16 << 20) as s:
            _consume_stream(lambda: s.read(16 << 20))
    except Exception:
        headers.clear()
        with gzip.open(sessions_gz, "rb") as f:
            _consume_stream(lambda: f.read(8 << 20))

    assert len(headers) == expected_n, f"header count mismatch: {len(headers)} != {expected_n}"

    resolved = np.full(expected_n, -1, dtype=np.int8)
    repos = [""] * expected_n
    rkeys = [""] * expected_n
    canons = [""] * expected_n
    for i, h in enumerate(headers):
        ti = h.find(b'"text":')
        if ti > 0:
            sub = h[:ti]
            mr = _RE_RES.search(sub)
            m1 = _RE_REPO.search(sub)
            m2 = _RE_RKEY.search(sub)
            if m1 is not None and m2 is not None:
                if mr is not None:
                    v = mr.group(1)
                    resolved[i] = 1 if v in (b"1", b"true") else (0 if v in (b"0", b"false") else -1)
                r1 = _norm_key(m1.group(1).decode("utf-8"))
                r2 = _norm_key(m2.group(1).decode("utf-8"))
                repos[i] = r1
                rkeys[i] = r2
                c1 = ES.canon_repo_key(r1)
                c2 = ES.canon_repo_key(r2)
                assert c1 == c2 and r1 not in _INVALID_KEYS and r2 not in _INVALID_KEYS
                canons[i] = c1
                continue
        d = json.loads(h)
        rv = d.get("resolved")
        resolved[i] = -1 if rv is None else int(bool(rv))
        r1 = _norm_key(str(d.get("repo") or ""))
        r2 = _norm_key(str(d.get("repo_key") or ""))
        c1 = ES.canon_repo_key(r1)
        c2 = ES.canon_repo_key(r2)
        assert c1 == c2 and r1 not in _INVALID_KEYS and r2 not in _INVALID_KEYS
        repos[i] = r1
        rkeys[i] = r2
        canons[i] = c1
    return resolved, repos, rkeys, canons


def decode_full_session(src_toks, src_offs: np.ndarray, src_dec: tr.SourceDecoder, idx: int) -> str:
    slo, shi = int(src_offs[idx, 0]), int(src_offs[idx, 1])
    has_bos = (shi > slo) and (int(src_toks[slo]) == src_dec.bos_id)
    has_eos = (shi > slo + int(has_bos)) and (int(src_toks[shi - 1]) == src_dec.eos_id)
    return src_dec._packed.text(src_toks[slo : shi - int(has_eos)])


def build_disjoint_heldout_panels(src_toks, src_offs, src_dec, resolved, repos, rkeys, canons):
    """Select 2 disjoint 96-session held-out repo panels on `/data/train` and exclude both from fit."""
    n = len(src_offs)
    c_repo = Counter(repos)
    c_rkey = Counter(rkeys)
    c_canon = Counter(canons)

    lens = src_offs[:, 1] - src_offs[:, 0]
    min_l = int(max(512, min(32768 // 2, float(np.quantile(lens, 0.15)))))
    max_l = int(max(32768, float(np.quantile(lens, 0.90))))

    by_canon = {}
    for i in range(n):
        if int(resolved[i]) != 1:
            continue
        if not (min_l <= int(lens[i]) <= max_l):
            continue
        if max(c_repo[repos[i]], c_rkey[rkeys[i]], c_canon[canons[i]]) <= 2:
            by_canon.setdefault(canons[i], []).append(i)

    rng = np.random.default_rng(PANEL_RNG_SEED)
    cand_canons = sorted(by_canon.keys())
    rng.shuffle(cand_canons)

    need = 2 * PANEL_SIZE
    picked = []
    used_repos = set()
    used_rkeys = set()
    used_canons = set()
    used_rhash = set()
    panel_rhash = {}

    for ck in cand_canons:
        grp = list(by_canon[ck])
        if len(grp) > 1:
            rng.shuffle(grp)
        for idx in grp:
            r1, r2 = repos[idx], rkeys[idx]
            if r1 in used_repos or r2 in used_rkeys or ck in used_canons:
                continue
            slo, shi = int(src_offs[idx, 0]), int(src_offs[idx, 1])
            body_s, _, _ = src_dec.decode_body(src_toks, slo, shi)
            rh = tr._extract_repo_hash_str(body_s)
            if rh == 0 or rh in used_rhash:
                continue
            txt = decode_full_session(src_toks, src_offs, src_dec, idx)
            asst = score.assistant_spans(txt)
            tcs = score.tool_call_spans(txt, asst)
            ags = score.tool_args_spans(txt, tcs)
            if not ags or score.span_bytes(txt, ags) <= 0:
                continue
            picked.append(int(idx))
            used_repos.add(r1)
            used_rkeys.add(r2)
            used_canons.add(ck)
            used_rhash.add(rh)
            panel_rhash[int(idx)] = int(rh)
            break
        if len(picked) == need:
            break

    assert len(picked) == need, f"insufficient eligible disjoint repos: {len(picked)} < {need}"
    rng.shuffle(picked)
    panel_a = sorted(picked[:PANEL_SIZE])
    panel_b = sorted(picked[PANEL_SIZE:need])

    # Strict panel disjointness checks across session indices, `repo`, `repo_key`, `canon_repo_key`, and path hash
    assert set(panel_a).isdisjoint(panel_b)
    for getter in (lambda i: repos[i], lambda i: rkeys[i], lambda i: canons[i], lambda i: panel_rhash[i]):
        sa = {getter(i) for i in panel_a}
        sb = {getter(i) for i in panel_b}
        assert len(sa) == PANEL_SIZE and len(sb) == PANEL_SIZE and sa.isdisjoint(sb)

    # Exclude ALL `/data/train` sessions sharing `repo`, `repo_key`, or canonical repo key with EITHER panel
    exclude_src_set = {
        i
        for i in range(n)
        if repos[i] in used_repos or rkeys[i] in used_rkeys or canons[i] in used_canons
    }
    assert set(panel_a).issubset(exclude_src_set) and set(panel_b).issubset(exclude_src_set)

    panel_meta = {}
    for name, idxs in (("panel_a", panel_a), ("panel_b", panel_b)):
        tot_chars = 0
        tot_bytes = 0
        arg_calls = 0
        arg_chars = 0
        arg_bytes = 0
        rc1_n = 0
        for idx in idxs:
            txt = decode_full_session(src_toks, src_offs, src_dec, idx)
            asst = score.assistant_spans(txt)
            tcs = score.tool_call_spans(txt, asst)
            ags = score.tool_args_spans(txt, tcs)
            tot_chars += len(txt)
            tot_bytes += len(txt.encode("utf-8"))
            arg_calls += len(ags)
            arg_chars += sum(b - a for a, b in ags)
            arg_bytes += score.span_bytes(txt, ags)
            if max(c_repo[repos[idx]], c_rkey[rkeys[idx]], c_canon[canons[idx]]) == 1:
                rc1_n += 1
        panel_meta[name] = dict(
            sessions=len(idxs),
            unique_repos=len({repos[i] for i in idxs}),
            unique_repo_keys=len({rkeys[i] for i in idxs}),
            rc1_sessions=rc1_n,
            rc2_sessions=len(idxs) - rc1_n,
            parity_chars=tot_chars,
            actual_bytes=tot_bytes,
            tool_args_calls=arg_calls,
            tool_args_parity_chars=arg_chars,
            tool_args_actual_bytes=arg_bytes,
        )

    return panel_a, panel_b, exclude_src_set, used_repos, used_rkeys, used_canons, used_rhash, panel_meta


def extract_pinned_slices_and_spans(
    src_toks,
    src_offs: np.ndarray,
    src_dec: tr.SourceDecoder,
    seed: int,
    exclude_src_set: set,
    repos: list,
    rkeys: list,
    canons: list,
    held_repos: set,
    held_rkeys: set,
    held_canons: set,
    held_rhash: set,
):
    """Reproduce exact stock slice selection from `fit_copy_tokenizer` and compare stock vs round-robin spans."""
    avail = [i for i in range(len(src_offs)) if i not in exclude_src_set]
    n_avail = len(avail)
    n_fit = min(n_avail, max(8, int(FIT_DOCS)))
    rng = np.random.default_rng(seed + 1337)

    raw_budget = int(max(4.0, float(MAX_MB)) * 1024 * 1024)
    tc_budget = int(raw_budget * max(0.0, min(0.30, float(TC_FRAC))))
    sl_toks = max(512, int(SLICE_TOKS))

    cand_n = min(n_avail, max(n_fit, int(n_fit * 2)))
    if cand_n < n_avail:
        cand_idxs = [avail[int(ci)] for ci in rng.choice(n_avail, size=cand_n, replace=False)]
    else:
        cand_idxs = list(avail)
        rng.shuffle(cand_idxs)

    texts = []
    text_src_idxs = []
    overflow = []
    overflow_src_idxs = []
    seen_repos = set()
    raw_parity_chars = 0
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
            if src_dec.eot_id is not None:
                h_end = min(shi, slo + max(sl_toks, L // 4))
                eots_h = np.flatnonzero(src_toks[slo:h_end] == src_dec.eot_id)
                sys_end = (int(eots_h[0]) + 1) if len(eots_h) > 0 else 0
            else:
                sys_end = 0
            sys_skip = min(sys_end, max(0, L - sl_toks))
            max_lo = max(sys_skip, L - sl_toks)
            off_s = int(rng.integers(sys_skip, max_lo + 1)) if max_lo > sys_skip else sys_skip
            a, b = slo + off_s, slo + off_s + sl_toks
        s, _, _ = src_dec.decode_body(src_toks, a, b)
        if not s:
            continue
        rh = tr._extract_repo_hash_str(s)
        if rh == 0 or rh not in seen_repos:
            if rh != 0:
                seen_repos.add(rh)
            texts.append(s)
            text_src_idxs.append(int(idx))
            raw_parity_chars += len(s)
            if (len(texts) >= n_fit or raw_parity_chars >= raw_budget) and len(texts) >= min(64, n_avail):
                break
        elif len(overflow) < n_fit:
            overflow.append(s)
            overflow_src_idxs.append(int(idx))

    pass1_texts = len(texts)
    if raw_parity_chars < raw_budget and len(texts) < n_fit and overflow:
        for s, idx in zip(overflow, overflow_src_idxs):
            texts.append(s)
            text_src_idxs.append(int(idx))
            raw_parity_chars += len(s)
            if len(texts) >= n_fit or raw_parity_chars >= raw_budget:
                break

    # Verify strict zero repository leakage on both `repo` and `repo_key`
    assert all(i not in exclude_src_set for i in text_src_idxs)
    assert all(
        repos[i] not in held_repos and rkeys[i] not in held_rkeys and canons[i] not in held_canons
        for i in text_src_idxs
    )
    rhash_overlap = sum(1 for s in texts if tr._extract_repo_hash_str(s) in held_rhash)

    # Extract all complete `<tool_call>...</tool_call>` spans per pinned slice
    per_text_spans = []
    for s in texts:
        spans_i = []
        pos_tc = 0
        while True:
            p0 = s.find("<tool_call>", pos_tc)
            if p0 < 0:
                break
            p1 = s.find("</tool_call>", p0 + 11)
            if p1 < 0:
                break
            spans_i.append(s[p0 : p1 + 12])
            pos_tc = p1 + 12
        per_text_spans.append(spans_i)

    # 1. Stock greedy sequential span fill up to `tc_budget` parity chars (verified against literal `train.py` loop)
    lit_spans = []
    lit_chars = 0
    if tc_budget > 0:
        for s in texts:
            pos_tc = 0
            while lit_chars < tc_budget:
                p0 = s.find("<tool_call>", pos_tc)
                if p0 < 0:
                    break
                p1 = s.find("</tool_call>", p0 + 11)
                if p1 < 0:
                    break
                sp = s[p0 : p1 + 12]
                lit_spans.append(sp)
                lit_chars += len(sp)
                pos_tc = p1 + 12
            if lit_chars >= tc_budget:
                break

    stock_spans = []
    stock_tids = []
    stock_chars = 0
    if tc_budget > 0:
        for ti, spans_i in enumerate(per_text_spans):
            for sp in spans_i:
                if stock_chars >= tc_budget:
                    break
                stock_spans.append(sp)
                stock_tids.append(ti)
                stock_chars += len(sp)
            if stock_chars >= tc_budget:
                break
    assert stock_spans == lit_spans and stock_chars == lit_chars

    # 2. 1-span-per-text round-robin complete span fill up to `tc_budget` parity chars
    rr_spans = []
    rr_tids = []
    rr_chars = 0
    rr_passes = 0
    if tc_budget > 0:
        r = 0
        while rr_chars < tc_budget:
            progressed = False
            for ti, spans_i in enumerate(per_text_spans):
                if r < len(spans_i):
                    progressed = True
                    sp = spans_i[r]
                    rr_spans.append(sp)
                    rr_tids.append(ti)
                    rr_chars += len(sp)
                    if rr_chars >= tc_budget:
                        break
            if not progressed:
                break
            r += 1
            rr_passes = r

    def _span_summary(spans, tids):
        uniq_t = set(tids)
        per_t = Counter(tids)
        return dict(
            tc_spans=len(spans),
            unique_fit_texts=len(uniq_t),
            unique_fit_repos=len({repos[text_src_idxs[ti]] for ti in uniq_t}),
            unique_fit_repo_keys=len({rkeys[text_src_idxs[ti]] for ti in uniq_t}),
            max_text_index_reached=max(tids) if tids else -1,
            max_spans_per_text=max(per_t.values()) if per_t else 0,
            tc_parity_chars=sum(len(sp) for sp in spans),
            tc_actual_bytes=sum(len(sp.encode("utf-8")) for sp in spans),
        )

    stock_cov = _span_summary(stock_spans, stock_tids)
    rr_cov = _span_summary(rr_spans, rr_tids)
    rr_cov["round_robin_passes"] = rr_passes
    ratio = rr_cov["unique_fit_texts"] / max(1, stock_cov["unique_fit_texts"])

    return dict(
        seed=seed,
        avail_sessions=n_avail,
        excluded_sessions=len(exclude_src_set),
        raw_budget_parity_chars=raw_budget,
        tc_budget_parity_chars=tc_budget,
        fit_texts=len(texts),
        pass1_unique_repo_slices=pass1_texts,
        overflow_slices=len(texts) - pass1_texts,
        unique_fit_repos_total=len({repos[i] for i in text_src_idxs}),
        unique_fit_repo_keys_total=len({rkeys[i] for i in text_src_idxs}),
        fit_panel_rhash_overlap=rhash_overlap,
        raw_parity_chars=raw_parity_chars,
        raw_actual_bytes=sum(len(s.encode("utf-8")) for s in texts),
        texts_with_complete_tc=sum(1 for sp in per_text_spans if sp),
        avail_complete_tc_spans=sum(len(sp) for sp in per_text_spans),
        avail_tc_parity_chars=sum(len(x) for sp in per_text_spans for x in sp),
        avail_tc_actual_bytes=sum(len(x.encode("utf-8")) for sp in per_text_spans for x in sp),
        stock=stock_cov,
        round_robin=rr_cov,
        identical_span_multiset=(Counter(stock_spans) == Counter(rr_spans)),
        unique_fit_texts_ratio=ratio,
        passes_3x_gate=(rr_cov["unique_fit_texts"] >= 3 * stock_cov["unique_fit_texts"]),
    )


def main():
    t0 = time.perf_counter()
    src_toks, src_offs = tr.load_source_tokens(TRAIN_DIR)
    src_dec = tr.SourceDecoder(SRC_TOK_PATH)
    resolved, repos, rkeys, canons = scan_train_headers(f"{TRAIN_DIR}/sessions.jsonl.gz", len(src_offs))

    (
        _panel_a,
        _panel_b,
        exclude_src_set,
        held_repos,
        held_rkeys,
        held_canons,
        held_rhash,
        panel_meta,
    ) = build_disjoint_heldout_panels(src_toks, src_offs, src_dec, resolved, repos, rkeys, canons)

    coverage_by_seed = {}
    for seed in SEEDS:
        coverage_by_seed[str(seed)] = extract_pinned_slices_and_spans(
            src_toks,
            src_offs,
            src_dec,
            seed,
            exclude_src_set,
            repos,
            rkeys,
            canons,
            held_repos,
            held_rkeys,
            held_canons,
            held_rhash,
        )

    gate_3x = all(coverage_by_seed[str(s)]["passes_3x_gate"] for s in SEEDS)
    status = "passed_3x_coverage_gate_ready_for_followup" if gate_3x else "stopped_failed_3x_coverage_gate"
    raw_budget = int(MAX_MB * 1024 * 1024)
    out = dict(
        claim="9b5c8b1",
        stage="first_stage_coverage_audit",
        status=status,
        official=False,
        train_only=True,
        corpus=dict(
            split="train",
            total_sessions=int(len(src_offs)),
            excluded_sessions=len(exclude_src_set),
            available_fit_sessions=int(len(src_offs)) - len(exclude_src_set),
        ),
        budgets=dict(
            target_vocab=TARGET_VOCAB,
            fit_docs=FIT_DOCS,
            slice_toks=SLICE_TOKS,
            max_mb=MAX_MB,
            tc_frac=TC_FRAC,
            raw_budget_parity_chars=raw_budget,
            tc_budget_parity_chars=int(raw_budget * TC_FRAC),
        ),
        panels=panel_meta,
        coverage=coverage_by_seed,
        gates=dict(coverage_3x=gate_3x),
        elapsed_s=round(time.perf_counter() - t0, 2),
    )
    print(json.dumps(out, indent=2), flush=True)


if __name__ == "__main__":
    main()
