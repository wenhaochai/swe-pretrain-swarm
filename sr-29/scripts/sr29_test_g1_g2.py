"""One-at-a-time paired-seed {101, 202} unseen-repo /data/train CRN ablation on frozen data_ref v2:
- Anchor exp15_v2_ctrl15 : s101=3.14642 | s202=3.17015 | mean=3.15828
- Anchor exp16_v2_groupb15: s101=2.97335 | s202=3.02834 | mean=3.00085 (-0.15744 vs exp15)
- G1_iso_brace_gutter: exp16 + brace-isolated & cat-n/JSON indent-isomorphic BPE pat + tc_spans special strip (0 model.py diff)
- G2_loss_weights    : exp16 + dead-token loss downweight & copy_src upweight (w_tool=0.04, w_think=0.08, w_copy_src=0.50)
- G3_both            : exp16 + G1 + G2 + DDP stage-handoff (ep_next, frac_next) broadcast
Strictly 0 /data/dev reads.
"""
import json
import os
import re
import shutil
import subprocess
import sys
import time
import numpy as np

EXP16 = "/workspace/exp16_v2_groupb15"
BENCH_DIR = "/tmp/sr29_crn_bench"
VAL_JSONL = os.path.join(BENCH_DIR, "val_unseen_train_only.jsonl")
assert os.path.isfile(VAL_JSONL) and "dev" not in VAL_JSONL

WORK_ROOT = "/tmp/sr29_g1_g2_arms"
shutil.rmtree(WORK_ROOT, ignore_errors=True)
os.makedirs(WORK_ROOT, exist_ok=True)

PAT_ISO_BRACE_GUTTER_LIT = '''(
    r'[{}]|'
    r'[\\r\\n]+ *\\p{N}{1,6}\\t|'
    r'(?:\\\\\\\\[nrt])+|(?:\\\\[nrt])+|'
    r' ?(?:\\\\\\\\["\\'\\\\])+[^\\s\\\\\\p{L}\\p{N}"{}]*| ?(?:\\\\["\\'\\\\])+[^\\s\\\\\\p{L}\\p{N}"{}]*|\\\\u[0-9a-fA-F]{4}|'
    r'(?:\\'s|\\'t|\\'re|\\'ve|\\'m|\\'ll|\\'d)|'
    r'[^\\r\\n\\t"\\p{L}\\p{N}\\\\{}]?\\p{L}+|\\p{N}{1,3}|'
    r' ?[^\\s\\\\\\p{L}\\p{N}{}]+|\\\\+|[\\r\\n]+|\\t+| +|\\s+'
)'''


def apply_g1_train(src: str) -> str:
    old_sig = "    pat_str: str = M.ISO_HOMO_COPY_BPE_PAT,"
    new_sig = f"    pat_str: str = {PAT_ISO_BRACE_GUTTER_LIT},"
    assert old_sig in src, "old_sig not found"
    out = src.replace(old_sig, new_sig, 1)

    old_tc = """    for span in tc_spans:
        chunks.append(span)"""
    new_tc = """    for span in tc_spans:
        sc = span
        for st in specials:
            if st in sc:
                sc = sc.replace(st, "\\n")
        if sc:
            chunks.append(sc)"""
    assert old_tc in out, "old_tc not found"
    out = out.replace(old_tc, new_tc, 1)
    return out


def apply_g2_train(src: str) -> str:
    pairs = [
        ('ap.add_argument("--w_copy_src", type=float, default=0.42)', 'ap.add_argument("--w_copy_src", type=float, default=0.50)'),
        ('ap.add_argument("--w_think", type=float, default=0.20)', 'ap.add_argument("--w_think", type=float, default=0.08)'),
        ('ap.add_argument("--w_tool", type=float, default=0.11)', 'ap.add_argument("--w_tool", type=float, default=0.04)'),
    ]
    out = src
    for a, b in pairs:
        assert a in out, f"missing {a}"
        out = out.replace(a, b, 1)
    return out


def apply_handoff_sync(src: str) -> str:
    old_h = "                        ep_next, frac_next = loader.cursor_state(stage_steps)"
    new_h = """                        ep_next, frac_next = loader.cursor_state(stage_steps)
                        if use_ddp:
                            _cur_sync = [int(ep_next), float(frac_next)]
                            dist.broadcast_object_list(_cur_sync, src=0)
                            ep_next, frac_next = int(_cur_sync[0]), float(_cur_sync[1])"""
    assert old_h in src, "old_h not found"
    return src.replace(old_h, new_h, 1)


base_train = open(os.path.join(EXP16, "train.py")).read()
g1_train = apply_handoff_sync(apply_g1_train(base_train))
g2_train = apply_handoff_sync(apply_g2_train(base_train))
g3_train = apply_handoff_sync(apply_g2_train(apply_g1_train(base_train)))

for name, tr_s in [
    ("G1_iso_brace_gutter", g1_train),
    ("G2_loss_weights", g2_train),
    ("G3_both", g3_train),
]:
    d = os.path.join(WORK_ROOT, name)
    shutil.copytree(EXP16, d)
    open(os.path.join(d, "train.py"), "w").write(tr_s)

print("=== [1] Full V=32,768 Tokenizer Straddle + Copy2g + Fit-Wall Audit on /data/train (0 /data/dev reads) ===", flush=True)
ARGS_CHAR_RE = re.compile(r'<tool_call>\s*\{[^}]*"arguments"\s*:\s*(\{.*?\})\s*\}\s*</tool_call>', re.DOTALL)

for label, mod_dir in [("exp16_base", EXP16), ("G1_iso_brace_gutter", os.path.join(WORK_ROOT, "G1_iso_brace_gutter"))]:
    for m in ("train", "model", "extra_stream"):
        sys.modules.pop(m, None)
    sys.path.insert(0, mod_dir)
    import model as M_cur
    import train as T_cur
    import extra_stream as ES_cur

    src_toks, src_offs = T_cur.load_source_tokens("/data/train", "/data/tokenizer/tokenizer.json", rank=0, use_ddp=False)
    src_dec = T_cur.SourceDecoder("/data/tokenizer/tokenizer.json")
    disc = ES_cur.auto_discover_subsets("/data/train")
    t0 = time.perf_counter()
    ctok = T_cur.fit_copy_tokenizer(
        src_toks, src_offs, src_dec,
        target_vocab=32768, fit_docs=2800, seed=42,
        slice_toks=4096, max_mb=48.0, tc_frac=0.10,
        extra_gz_paths=list(disc.get("paths", {}).values()),
        tc_cycle=True, max_sys_macros=12,
    )
    dt_fit = time.perf_counter() - t0
    tagger = T_cur.ToolArgsTokenTagger(ctok)
    _, _, _, conj_stats = M_cur.build_transducer_conjugate_tables(ctok, ctok.vocab_size)

    # Audit on VAL_JSONL (unseen /data/train repos) + 60 /data/train sessions
    val_docs = [json.loads(ln)["text"] for ln in open(VAL_JSONL) if ln.strip()]
    for idx in np.linspace(0, len(src_offs) - 1, 60, dtype=int):
        s_d, _, _ = src_dec.decode_body(src_toks, int(src_offs[idx, 0]), int(src_offs[idx, 1]))
        val_docs.append(s_d)

    n_spans = 0
    s_strad = 0
    e_strad = 0
    tot_b = 0
    tot_tok = 0
    c6 = 0
    c7 = 0
    for s_doc in val_docs:
        ids_d = ctok.encode(s_doc)
        assert ctok.decode(ids_d) == s_doc
        offs_d = ctok.token_offsets(s_doc)
        assert len(offs_d) == len(ids_d)
        tot_b += len(s_doc.encode("utf-8"))
        tot_tok += max(1, len(ids_d))
        cats_d = tagger.tag_session_slice(np.asarray(ids_d, dtype=np.int64), 0, len(ids_d))
        c6 += int((cats_d == 6).sum())
        c7 += int((cats_d == 7).sum())
        offs_arr = np.asarray(offs_d, dtype=np.int64)
        for m_a in ARGS_CHAR_RE.finditer(s_doc):
            a_c, b_c = m_a.span(1)
            n_spans += 1
            # token whose end-1 is >= a_c and start < a_c straddles start
            in_mask = (offs_arr[:, 1] - 1 >= a_c) & (offs_arr[:, 1] - 1 < b_c) & (offs_arr[:, 1] > offs_arr[:, 0])
            idxs = np.flatnonzero(in_mask)
            if len(idxs) > 0 and offs_arr[idxs[0], 0] < a_c:
                s_strad += 1
            # token with start < b_c and end > b_c straddles end
            end_cross = (offs_arr[:, 0] < b_c) & (offs_arr[:, 1] > b_c)
            if np.any(end_cross):
                e_strad += 1
    copy2g = 100.0 * c7 / max(1, c6 + c7)
    print(
        f"[{label:19s}] fit={dt_fit:.2f}s | B/tok={tot_b/tot_tok:.3f} | Copy2g={copy2g:.2f}% "
        f"| straddle=({100.0*s_strad/max(1,n_spans):.1f}%/{100.0*e_strad/max(1,n_spans):.1f}% of {n_spans}) "
        f"| conj={conj_stats}",
        flush=True,
    )
    sys.path.pop(0)

print("\n=== [2] Paired-Seed {101, 202} Unseen-Repo /data/train CRN Ablation on Frozen data_ref v2 ===", flush=True)
print("[Anchor exp15_v2_ctrl15 ] s101=3.14642 | s202=3.17015 | mean=3.15828", flush=True)
print("[Anchor exp16_v2_groupb15] s101=2.97335 | s202=3.02834 | mean=3.00085 (-0.15744 vs exp15)", flush=True)

for label in ("G1_iso_brace_gutter", "G2_loss_weights", "G3_both"):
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
        print(
            f"[{label:20s} | seed={seed}] bpb_tool_args={bpb:.5f} "
            f"(d_exp16={bpb - (2.97335 if seed==101 else 3.02834):+.5f}) ({dt_tr:.1f}s)",
            flush=True,
        )
        shutil.rmtree(ckpt_d, ignore_errors=True)
    m = float(np.mean(vals))
    print(f"--> {label:20s} mean={m:.5f} (d_exp16={m - 3.00085:+.5f}, d_exp15={m - 3.15828:+.5f})", flush=True)
