"""One-at-a-time paired-seed {101, 202} unseen-repo /data/train CRN ablation on frozen data_ref v2:
- Base: exp16_v2_groupb15 (mean = 3.00085: s101=2.97335, s202=3.02834; vs exp15_v2_ctrl15 mean = 3.15828)
- E1: + K=8 Best-Fit Open-Bin < T packing + disjoint full-schedule worker sharding in extra_stream.py
- E2: + tc_spans special-token strip + Bidirectional 1st+2nd-Order RFC-8259 Escape-Conjugate Completion in fit_copy_tokenizer
- E3: + E1 + E2 combined
Plus full V=32,768 tokenizer transducer audit + real /data/train/extra 32K packed elig_frac audit (0 /data/dev reads).
"""
import json
import os
import shutil
import subprocess
import sys
import time
import numpy as np

EXP16 = "/workspace/exp16_v2_groupb15"
BENCH_DIR = "/tmp/sr29_crn_bench"
VAL_JSONL = os.path.join(BENCH_DIR, "val_unseen_train_only.jsonl")
assert os.path.isfile(VAL_JSONL) and "dev" not in VAL_JSONL

WORK_ROOT = "/tmp/sr29_e1_e2_arms"
shutil.rmtree(WORK_ROOT, ignore_errors=True)
os.makedirs(WORK_ROOT, exist_ok=True)


def make_e1_extra_py(src_text: str) -> str:
    # 1. Full weighted schedule on every worker + disjoint worker line sharding
    old_start_sched = """        buckets = [[] for _ in range(self._n_workers)]
        for i, (sub, w) in enumerate(self._subset_weights):
            buckets[i % self._n_workers].extend([sub] * w)"""
    new_start_sched = """        full_sched = [sub for sub, w in self._subset_weights for _ in range(w)]
        buckets = [list(full_sched) for _ in range(self._n_workers)]"""
    assert old_start_sched in src_text, "old_start_sched not found"
    out = src_text.replace(old_start_sched, new_start_sched, 1)

    old_n_workers = "self._n_workers = max(1, min(int(n_workers), len(self._subset_weights))) if self.enabled else 0"
    new_n_workers = "self._n_workers = max(1, int(n_workers)) if self.enabled else 0"
    assert old_n_workers in out, "old_n_workers not found"
    out = out.replace(old_n_workers, new_n_workers, 1)

    old_iter_mod = """        mod = self.world * stride_mult
        pass_idx = 0
        is_mp = (wid >= 0 and self._mp_stop is not None)
        stop_check = self._mp_stop.is_set if is_mp else self._stop_evt.is_set
        while not stop_check():
            target_rem = (self.rank + pass_idx * self.world) % mod"""
    new_iter_mod = """        eff_w = max(1, self._n_workers) if wid >= 0 else 1
        w_off = max(0, wid)
        base_span = self.world * eff_w
        mod = base_span * stride_mult
        pass_idx = 0
        is_mp = (wid >= 0 and self._mp_stop is not None)
        stop_check = self._mp_stop.is_set if is_mp else self._stop_evt.is_set
        while not stop_check():
            target_rem = (self.rank + w_off * self.world + pass_idx * base_span) % mod"""
    assert old_iter_mod in out, "old_iter_mod not found"
    out = out.replace(old_iter_mod, new_iter_mod, 1)

    old_iter_call = "iters = {sub: self._iter_subset_docs(sub, wid=wid if is_mp else -1) for sub in uniq_subs}"
    new_iter_call = "iters = {sub: self._iter_subset_docs(sub, wid=wid) for sub in uniq_subs}"
    assert old_iter_call in out
    out = out.replace(old_iter_call, new_iter_call, 1)

    # Note: in _iter_subset_docs, distinguish is_mp via `self._mp_stop is not None and self._mp_stats is not None`
    out = out.replace(
        "is_mp = (wid >= 0 and self._mp_stop is not None)",
        "is_mp = (wid >= 0 and self._mp_stop is not None and self._mp_stats is not None)",
        1,
    )

    # 2. K=8 Best-Fit Open-Bin < T packing
    old_pack_init = """        pack_ids = None
        pack_cats = None
        pack_elig = None
        pack_pos = 0
        pack_T = 0
        doc_seq = wid * 1000003
        Q = self._max_queue
        M = self._shm_max_T

        def _reset_pack(T: int):
            nonlocal pack_ids, pack_cats, pack_elig, pack_pos, pack_T
            pack_ids = np.full(T, self.bos_id, dtype=np.int64)
            pack_cats = np.zeros(T, dtype=np.uint8)
            pack_elig = np.zeros(T, dtype=bool)
            pack_pos = 0
            pack_T = T"""
    new_pack_init = """        K_BINS = 8
        b_ids = None
        b_cats = None
        b_elig = None
        b_pos = None
        pack_T = 0
        doc_seq = wid * 1000003
        Q = self._max_queue
        M = self._shm_max_T

        def _reset_one_bin(k_i: int, T: int):
            b_ids[k_i] = np.full(T, self.bos_id, dtype=np.int64)
            b_cats[k_i] = np.zeros(T, dtype=np.uint8)
            b_elig[k_i] = np.zeros(T, dtype=bool)
            b_pos[k_i] = 0

        def _reset_pack(T: int):
            nonlocal b_ids, b_cats, b_elig, b_pos, pack_T
            b_ids = [np.full(T, self.bos_id, dtype=np.int64) for _ in range(K_BINS)]
            b_cats = [np.zeros(T, dtype=np.uint8) for _ in range(K_BINS)]
            b_elig = [np.zeros(T, dtype=bool) for _ in range(K_BINS)]
            b_pos = [0] * K_BINS
            pack_T = T"""
    assert old_pack_init in out, "old_pack_init not found"
    out = out.replace(old_pack_init, new_pack_init, 1)

    out = out.replace("if pack_ids is None or pack_T != T:", "if b_ids is None or pack_T != T:", 1)

    old_lt_branch = """                else:
                    cats = self._tag_doc_slice(ids, 0, L)
                    if pack_pos + L > T and pack_pos > 0:
                        _pad_tail_2048(pack_ids, pack_pos, T, self.eos_id)
                        _emit_window(pack_ids, pack_cats, pack_elig)
                        _reset_pack(T)
                    pack_ids[pack_pos : pack_pos + L] = ids
                    pack_cats[pack_pos : pack_pos + L] = cats
                    pack_elig[pack_pos : pack_pos + L] = True
                    pack_pos += L
                    if pack_pos >= T - 256:
                        _pad_tail_2048(pack_ids, pack_pos, T, self.eos_id)
                        _emit_window(pack_ids, pack_cats, pack_elig)
                        _reset_pack(T)"""
    new_lt_branch = """                else:
                    cats = self._tag_doc_slice(ids, 0, L)
                    best_k = -1
                    best_after = -1
                    empty_k = -1
                    for k_i in range(K_BINS):
                        pk = b_pos[k_i]
                        if pk == 0 and empty_k < 0:
                            empty_k = k_i
                        elif pk > 0 and pk + L <= T and (pk + L) > best_after:
                            best_after = pk + L
                            best_k = k_i
                    k_use = best_k if best_k >= 0 else (empty_k if empty_k >= 0 else max(range(K_BINS), key=lambda j: b_pos[j]))
                    if b_pos[k_use] + L > T and b_pos[k_use] > 0:
                        _pad_tail_2048(b_ids[k_use], b_pos[k_use], T, self.eos_id)
                        _emit_window(b_ids[k_use], b_cats[k_use], b_elig[k_use])
                        _reset_one_bin(k_use, T)
                    pk = b_pos[k_use]
                    b_ids[k_use][pk : pk + L] = ids
                    b_cats[k_use][pk : pk + L] = cats
                    b_elig[k_use][pk : pk + L] = True
                    b_pos[k_use] = pk + L
                    if b_pos[k_use] >= max(T - 256, (T * 63) // 64):
                        if b_pos[k_use] < T:
                            _pad_tail_2048(b_ids[k_use], b_pos[k_use], T, self.eos_id)
                        _emit_window(b_ids[k_use], b_cats[k_use], b_elig[k_use])
                        _reset_one_bin(k_use, T)"""
    assert old_lt_branch in out, "old_lt_branch not found"
    out = out.replace(old_lt_branch, new_lt_branch, 1)
    return out


def make_e2_train_py(src_text: str) -> str:
    old_bpe_block = """    for span in tc_spans:
        chunks.append(span)

    n_bpe = max(256, int(target_vocab) - len(specials) - len(bodies))
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(pat_str), behavior="isolated", invert=False),
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=n_bpe,
        min_frequency=2,
        special_tokens=[],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(chunks, trainer=trainer)

    u2b = _bytes_to_unicode()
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
            nxt += 1"""

    new_bpe_block = """    for span in tc_spans:
        sc = span
        for st in specials:
            if st in sc:
                sc = sc.replace(st, "\\n")
        if sc:
            chunks.append(sc)

    n_bpe = max(256, int(target_vocab) - len(specials) - len(bodies))
    conj_reserve = min(512, max(64, (n_bpe - 256) // 32)) if n_bpe >= 512 else 0
    n_bpe_train = n_bpe + conj_reserve
    n_bpe_init = max(256, n_bpe - conj_reserve)

    pre_split = pre_tokenizers.Split(Regex(pat_str), behavior="isolated", invert=False)
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_split,
        pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False),
    ])
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=n_bpe_train,
        min_frequency=2,
        special_tokens=[],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tok.train_from_iterator(chunks, trainer=trainer)

    u2b = _bytes_to_unicode()
    rt = json.loads(tok.to_str())
    merges_all = rt["model"]["merges"]
    mergeable_ranks = {bytes([b]): b for b in range(256)}
    nxt = 256
    m_cursor = 0
    while m_cursor < len(merges_all) and nxt < n_bpe_init:
        m = merges_all[m_cursor]
        m_cursor += 1
        a, b = m if isinstance(m, (list, tuple)) else m.split(" ")
        ab = bytes(u2b[c] for c in a) + bytes(u2b[c] for c in b)
        if ab not in mergeable_ranks:
            mergeable_ranks[ab] = nxt
            nxt += 1

    if conj_reserve > 0 and nxt < n_bpe:
        def _rfc8259_unescape(b_in: bytes):
            if 92 not in b_in:
                return None
            out = bytearray()
            i_c, n_c, chg = 0, len(b_in), False
            while i_c < n_c:
                ch = b_in[i_c]
                if ch == 92 and i_c + 1 < n_c:
                    nx = b_in[i_c + 1]
                    if nx == 92:
                        out.append(92); i_c += 2; chg = True; continue
                    if nx == 34:
                        out.append(34); i_c += 2; chg = True; continue
                    if nx == 110:
                        out.append(10); i_c += 2; chg = True; continue
                    if nx == 114:
                        out.append(13); i_c += 2; chg = True; continue
                    if nx == 116:
                        out.append(9); i_c += 2; chg = True; continue
                out.append(ch)
                i_c += 1
            if not chg:
                return None
            raw_out = bytes(out)
            return raw_out if M.rfc8259_escape_bytes(raw_out) == b_in else None

        def _bpe_piece_local(piece: bytes, ranks: dict) -> list:
            parts = [bytes([b]) for b in piece]
            while len(parts) > 1:
                best_r = 1 << 30
                best_i = -1
                for i_p in range(len(parts) - 1):
                    r_p = ranks.get(parts[i_p] + parts[i_p + 1])
                    if r_p is not None and r_p < best_r:
                        best_r = r_p
                        best_i = i_p
                if best_i < 0:
                    break
                parts[best_i] = parts[best_i] + parts[best_i + 1]
                del parts[best_i + 1]
            return parts

        def _try_synth_conj(target_b: bytes, cur_nxt: int) -> int:
            if not target_b or target_b in mergeable_ranks or len(target_b) > 48:
                return cur_nxt
            try:
                s_tgt = target_b.decode("utf-8")
            except UnicodeDecodeError:
                return cur_nxt
            if len(pre_split.pre_tokenize_str(s_tgt)) != 1:
                return cur_nxt
            parts = _bpe_piece_local(target_b, mergeable_ranks)
            if len(parts) < 2 or cur_nxt + (len(parts) - 1) > n_bpe:
                return cur_nxt
            cur_b = parts[0]
            for p_b in parts[1:]:
                cur_b = cur_b + p_b
                if cur_b not in mergeable_ranks:
                    mergeable_ranks[cur_b] = cur_nxt
                    cur_nxt += 1
            return cur_nxt

        base_items = sorted(mergeable_ranks.items(), key=lambda kv: kv[1])
        for raw_b, _ in base_items:
            if nxt >= n_bpe:
                break
            if len(raw_b) < 1 or len(raw_b) > 32 or M._RE_GUTTER_BYTES.match(raw_b) is not None:
                continue
            if 92 in raw_b:
                pre_b = _rfc8259_unescape(raw_b)
                if pre_b is not None and M._RE_GUTTER_BYTES.match(pre_b) is None:
                    nxt = _try_synth_conj(pre_b, nxt)
            if any(c in raw_b for c in (9, 10, 13, 34, 92)):
                b_esc = M.rfc8259_escape_bytes(raw_b)
                if b_esc != raw_b:
                    nxt = _try_synth_conj(b_esc, nxt)

        if nxt < n_bpe:
            cur_items = sorted(mergeable_ranks.items(), key=lambda kv: kv[1])
            for b_seq, _ in cur_items:
                if nxt >= n_bpe:
                    break
                if len(b_seq) < 1 or len(b_seq) > 24 or M._RE_GUTTER_BYTES.match(b_seq) is not None:
                    continue
                b_esc1 = M.rfc8259_escape_bytes(b_seq)
                if b_esc1 != b_seq and b_esc1 in mergeable_ranks:
                    b_esc2 = M.rfc8259_escape_bytes(b_esc1)
                    if b_esc2 != b_esc1:
                        nxt = _try_synth_conj(b_esc2, nxt)

    while m_cursor < len(merges_all) and nxt < n_bpe:
        m = merges_all[m_cursor]
        m_cursor += 1
        a, b = m if isinstance(m, (list, tuple)) else m.split(" ")
        ba = bytes(u2b[c] for c in a)
        bb = bytes(u2b[c] for c in b)
        ab = ba + bb
        if ba in mergeable_ranks and bb in mergeable_ranks and ab not in mergeable_ranks:
            mergeable_ranks[ab] = nxt
            nxt += 1"""
    assert old_bpe_block in src_text, "old_bpe_block not found"
    return src_text.replace(old_bpe_block, new_bpe_block, 1)


base_extra = open(os.path.join(EXP16, "extra_stream.py")).read()
base_train = open(os.path.join(EXP16, "train.py")).read()
e1_extra = make_e1_extra_py(base_extra)
e2_train = make_e2_train_py(base_train)

arms = {
    "E1_plus_k8_pack": (e1_extra, base_train),
    "E2_plus_conj_complete": (base_extra, e2_train),
    "E3_plus_both": (e1_extra, e2_train),
}
for name, (ex_s, tr_s) in arms.items():
    d = os.path.join(WORK_ROOT, name)
    shutil.copytree(EXP16, d)
    open(os.path.join(d, "extra_stream.py"), "w").write(ex_s)
    open(os.path.join(d, "train.py"), "w").write(tr_s)

print("=== [1] Full V=32,768 Tokenizer Transducer + Roundtrip Audit & 32K Extra Packing Audit ===")
sys.path.insert(0, os.path.join(WORK_ROOT, "E3_plus_both"))
import model as M_e3
import train as T_e3
import extra_stream as ES_e3

src_toks, src_offs = T_e3.load_source_tokens("/data/train", "/data/tokenizer/tokenizer.json", rank=0, use_ddp=False)
src_dec = T_e3.SourceDecoder("/data/tokenizer/tokenizer.json")
disc = ES_e3.auto_discover_subsets("/data/train")
t_f0 = time.perf_counter()
ctok_32k = T_e3.fit_copy_tokenizer(
    src_toks, src_offs, src_dec, target_vocab=32768, fit_docs=1536, seed=42,
    slice_toks=6144, max_mb=32.0, tc_frac=0.10, tc_cycle=True, max_sys_macros=12,
    extra_gz_paths=list(disc.get("paths", {}).values()),
)
dt_fit = time.perf_counter() - t_f0
_, _, _, conj_stats = M_e3.build_transducer_conjugate_tables(ctok_32k, ctok_32k.vocab_size)
print(f"V=32,768 E3 CopyTikTok fit in {dt_fit:.2f}s | sys_macros={len(ctok_32k.system_bodies)} | conj_stats={conj_stats}")
# Verify roundtrip + token_offsets on 100 /data/train docs
for idx in np.linspace(0, len(src_offs) - 1, 100, dtype=int):
    s_doc, _, _ = src_dec.decode_body(src_toks, int(src_offs[idx, 0]), int(src_offs[idx, 1]))
    ids_doc = ctok_32k.encode(s_doc)
    assert ctok_32k.decode(ids_doc) == s_doc
    toffs = ctok_32k.token_offsets(s_doc)
    assert len(toffs) == len(ids_doc) and (not toffs or (toffs[0][0] == 0 and toffs[-1][1] == len(s_doc)))
print("100-doc V=32,768 roundtrip + token_offsets: PASS")

# Compare 32K ExtraWindowStream elig_frac & args/win (base 1-bin vs E1 K=8 Best-Fit)
tagger_32k = T_e3.ToolArgsTokenTagger(ctok_32k)
es_e3 = ES_e3.ExtraWindowStream(
    train_dir="/data/train", ctok=ctok_32k, tagger=tagger_32k, rank=0, world=8, seed=42,
    subsets="auto", discovered_info=disc, max_queue=40, target_T=32768, n_workers=2, use_mp=True,
)
t_p0 = time.perf_counter()
es_e3.start()
while es_e3.queue_depth() < 32 and (time.perf_counter() - t_p0) < 15.0:
    time.sleep(0.05)
dt_p32 = time.perf_counter() - t_p0
wins32 = [es_e3.try_pop_window(32768) for _ in range(32)]
es_e3.stop()
wins32 = [w for w in wins32 if w is not None]
eligs = [float(w[2].mean()) for w in wins32]
args_cnts = [int(((w[1] == 6) | (w[1] == 7))[w[2]].sum()) for w in wins32]
print(f"E1/E3 32K ExtraWindowStream: {len(wins32)} wins in {dt_p32:.2f}s | mean_elig={np.mean(eligs):.4f} (min={np.min(eligs):.4f}) | mean_sup_args/win={np.mean(args_cnts):.1f}")

print("\n=== [2] Paired-Seed {101, 202} Unseen-Repo /data/train CRN Ablation on Frozen data_ref v2 ===")
print("[Anchor exp15_v2_ctrl15 ] s101=3.14642 | s202=3.17015 | mean=3.15828")
print("[Anchor exp16_v2_groupb15] s101=2.97335 | s202=3.02834 | mean=3.00085 (-0.15744 vs exp15)")

for label in ("E1_plus_k8_pack", "E2_plus_conj_complete", "E3_plus_both"):
    sub_dir = os.path.join(WORK_ROOT, label)
    vals = []
    for seed in (101, 202):
        ckpt_d = os.path.join(BENCH_DIR, f"v2crn_{label}_s{seed}")
        shutil.rmtree(ckpt_d, ignore_errors=True)
        os.makedirs(ckpt_d, exist_ok=True)
        env = os.environ.copy()
        env["OMP_NUM_THREADS"] = "2"
        cmd_tr = [
            sys.executable, "-I", os.path.join(sub_dir, "train.py"),
            "--data", BENCH_DIR, "--out", ckpt_d, "--seed", str(seed),
            "--seq_len", "512", "--short_window", "128", "--sliding_window", "128", "--rel_extent", "128",
            "--batch", "2", "--max_steps", "28", "--layers", "2", "--hidden", "128", "--mlp_dim", "256",
            "--heads", "4", "--kv_heads", "2", "--head_dim", "32", "--rope_dim", "16",
            "--prog_3stage", "0", "--holdout_docs", "4", "--gap_probe_docs", "4", "--fold_val_temp", "0",
            "--compile", "0", "--preflight", "0", "--target_vocab", "4096", "--tok_fit_docs", "48",
            "--extra_start_frac", "0.20", "--extra_p_max", "0.35", "--ctx_warmup", "16",
        ]
        t0 = time.perf_counter()
        pr = subprocess.run(cmd_tr, capture_output=True, text=True, env=env)
        if pr.returncode != 0:
            print(pr.stdout[-2000:], pr.stderr[-2000:])
            raise RuntimeError(f"Train failed: {label} seed={seed}")
        dt_tr = time.perf_counter() - t0
        sc_pr = subprocess.run([
            sys.executable, "-m", "nanotb.score",
            "--submission", sub_dir, "--ckpt", ckpt_d, "--sessions", VAL_JSONL,
            "--gpus", "0", "--stateless", "--max-window", "512",
        ], capture_output=True, text=True, env=env)
        if sc_pr.returncode != 0:
            print(sc_pr.stdout, sc_pr.stderr)
            raise RuntimeError(f"Score failed: {label} seed={seed}")
        sc_j = json.loads(sc_pr.stdout.strip().splitlines()[-1])
        bpb = float(sc_j["bpb_tool_args"])
        vals.append(bpb)
        print(f"[{label:22s} | seed={seed}] bpb_tool_args={bpb:.5f} (d_exp16={bpb - (2.97335 if seed==101 else 3.02834):+.5f}) ({dt_tr:.1f}s)", flush=True)
        shutil.rmtree(ckpt_d, ignore_errors=True)
    m = float(np.mean(vals))
    print(f"--> {label:22s} mean={m:.5f} (d_exp16={m - 3.00085:+.5f}, d_exp15={m - 3.15828:+.5f})", flush=True)
