"""Matched two-seed CPU screen of owner AIR LR decay (arXiv 2610.40362) on static GAU."""
import gzip
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys

import numpy as np


def load_train_mod(recipe_dir: Path, name: str):
    sdir = str(recipe_dir.resolve())
    if sdir not in sys.path:
        sys.path.insert(0, sdir)
    spec = importlib.util.spec_from_file_location(name, str(recipe_dir / "train.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def verify_schedule_math(base_arch: Path, new_arch: Path):
    ta = load_train_mod(base_arch, "train_base_sched")
    tb = load_train_mod(new_arch, "train_air_sched")
    peak_lr = 0.012
    min_lr_frac = 0.015
    wsd_decay = 0.78
    stable_end = 1.0 - wsd_decay
    for i in range(1001):
        tf = i / 1000.0
        la, afa, mcda = ta.clock_wsd_schedule(
            step=100, t_frac=tf, peak_lr=peak_lr, warmup_steps=8, wsd_decay=wsd_decay, min_lr_frac=min_lr_frac
        )
        lb, afb, mcdb = tb.clock_wsd_schedule(
            step=100, t_frac=tf, peak_lr=peak_lr, warmup_steps=8, wsd_decay=wsd_decay, min_lr_frac=min_lr_frac
        )
        assert afa == afb and mcda == mcdb
        if tf <= stable_end:
            assert math.isclose(la, peak_lr, rel_tol=1e-14) and math.isclose(lb, peak_lr, rel_tol=1e-14)
        else:
            u = min(1.0, max(0.0, (tf - stable_end) / wsd_decay))
            lin_expected = peak_lr * (1.0 - (1.0 - min_lr_frac) * u)
            qk = (1.0 + 8.0 * u) ** -0.5
            qK = 9.0 ** -0.5
            fk = (qk - qK) / (1.0 - qK)
            air_expected = peak_lr * (min_lr_frac + (1.0 - min_lr_frac) * fk)
            assert math.isclose(la, lin_expected, rel_tol=1e-14)
            assert math.isclose(lb, air_expected, rel_tol=1e-14)
            if 0.0 < u < 1.0:
                assert lb < la
    return {"grid_points": 1001, "endpoints_exact": True, "interior_strictly_lower": True}


def build_fixture(src: Path, recipe_dir: Path, work: Path):
    sdir = str(recipe_dir.resolve())
    if sdir not in sys.path:
        sys.path.insert(0, sdir)
    import model as M
    import train as T

    split = work / "data" / "train"
    split.mkdir(parents=True)
    tok_path = Path(M.resolve_tokenizer_path(str(src / "tokenizer.json"), str(src))).resolve()
    (work / "data" / "tokenizer.json").symlink_to(tok_path)
    dec = T.SourceDecoder(str(tok_path))
    toks, offs = T.load_source_tokens(str(src / "train"))
    eot = dec.eot_id
    eos = np.uint32(dec.eos_id)

    fit, held = {}, {}
    proc = subprocess.Popen(
        ["/usr/bin/gzip", "-dc", str(src / "train" / "sessions.jsonl.gz")],
        stdout=subprocess.PIPE,
        text=True,
    )
    try:
        for i, line in enumerate(proc.stdout):
            slo, shi = int(offs[i, 0]), int(offs[i, 1])
            cap = min(shi - 1, slo + 2560)
            eots = np.flatnonzero(toks[slo:cap] == eot)
            if len(eots) < 3:
                continue
            row = json.loads(line)
            rk = row.get("repo_key") or ""
            if not rk:
                continue
            h0 = hashlib.sha1(rk.encode()).hexdigest().endswith("0")
            if h0 and (rk in fit or len(fit) >= 64):
                continue
            if (not h0) and (row.get("resolved") != 1 or rk in held or len(held) >= 24):
                continue
            picked = None
            for rel in eots.tolist():
                s, hb, _ = dec.decode_body(toks, slo, slo + rel + 1)
                if s.endswith("</tool_call><|eot_id|>") and '"arguments": {' in s:
                    picked = (i, slo, slo + rel + 1, ("<|begin_of_text|>" if hb else "") + s, row)
                    break
            if picked is None:
                continue
            if h0:
                fit[rk] = picked
            else:
                held[rk] = picked
            if len(fit) >= 64 and len(held) >= 24:
                break
    finally:
        proc.terminate()
        proc.wait()

    assert len(fit) == 64 and len(held) == 24 and not (set(fit) & set(held))
    pos = 0
    bounds = []
    with gzip.open(split / "sessions.jsonl.gz", "wt", encoding="utf-8") as f_ses, (split / "tokens.bin").open("wb") as f_bin:
        for rk, (_, a, b, txt, row) in fit.items():
            seg = np.append(np.asarray(toks[a:b], dtype=np.uint32), eos)
            f_bin.write(seg.tobytes())
            r_out = dict(row, text=txt)
            f_ses.write(json.dumps(r_out) + "\n")
            bounds.append((pos, pos + int(len(seg))))
            pos = bounds[-1][1]
    np.save(split / "offsets.npy", np.array(bounds, dtype=np.int64))

    held_meta = []
    with gzip.open(work / "held.jsonl.gz", "wt", encoding="utf-8") as f_held:
        for rk, (_, a, b, txt, row) in held.items():
            r_out = dict(row, text=txt)
            f_held.write(json.dumps(r_out) + "\n")
            held_meta.append({"id": r_out["id"], "repo_key": rk, "src_tokens": int(b - a + 1)})
    meta = {
        "fit_repos": len(fit),
        "fit_source_positions": int(pos),
        "held_repos": len(held),
        "held_source_positions": int(sum(m["src_tokens"] for m in held_meta)),
        "repo_overlap": 0,
    }
    (work / "held_meta.json").write_text(json.dumps(held_meta, indent=2) + "\n")
    (work / "fixture.json").write_text(json.dumps(meta, indent=2) + "\n")
    return meta


def paired_repo_ci(per_a, per_b, n_boot: int = 10000, seed: int = 0):
    assert len(per_a) == len(per_b) == 24
    assert [x["id"] for x in per_a] == [x["id"] for x in per_b]
    bits_a = np.array([x["bits_args"] for x in per_a], dtype=np.float64)
    bits_b = np.array([x["bits_args"] for x in per_b], dtype=np.float64)
    byts = np.array([x["bytes_args"] for x in per_a], dtype=np.float64)
    assert np.array_equal(byts, np.array([x["bytes_args"] for x in per_b], dtype=np.float64))
    wins = int(np.sum(bits_b < bits_a))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(byts), size=(n_boot, len(byts)))
    diffs = (bits_b[idx].sum(axis=1) - bits_a[idx].sum(axis=1)) / byts[idx].sum(axis=1)
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return {"repo_wins_B_over_24": wins, "ci95_B_minus_A": [float(lo), float(hi)]}


if sys.argv[1] == "unit":
    print(json.dumps(verify_schedule_math(Path(sys.argv[2]), Path(sys.argv[3]))))
elif sys.argv[1] == "one":
    recipe, work, out = map(Path, sys.argv[2:5])
    seed = int(sys.argv[5])
    arm = sys.argv[6]
    out.mkdir()
    os.sched_setaffinity(0, sorted(os.sched_getaffinity(0))[:4])
    sys.path.insert(0, str(recipe))
    import optim_zero1
    import torch
    import train
    import nanotb.bpb as nbpb
    from nanotb.appl import decode_offsets
    from nanotb.score import (
        assign,
        assistant_spans,
        load_model,
        model_output_mask,
        read_sessions,
        span_bytes,
        tool_args_spans,
        tool_call_spans,
        worker,
    )

    torch.set_num_threads(1)
    sched = []
    orig_opt_step = optim_zero1.ShardedSplitMuonH.step

    def rec_opt_step(self, lr, adam_lr, *a, **kw):
        if float(lr) > 0.0:
            sched.append([float(lr), float(adam_lr), float(kw.get("mom_cd_frac", 0.0))])
        return orig_opt_step(self, lr, adam_lr, *a, **kw)

    optim_zero1.ShardedSplitMuonH.step = rec_opt_step
    sys.argv = [
        str(recipe / "train.py"),
        "--data", str(work / "data"),
        "--out", str(out),
        "--seed", str(seed),
        *"--max_steps 96 --seq_len 256 --batch 4 --hidden 64 --layers 2 --mlp_dim 128 --heads 2 --kv_heads 2 --head_dim 32 --target_vocab 1024 --tok_fit_docs 64 --tok_fit_slice_toks 512 --tok_fit_max_mb 4 --compile 0 --ce_chunk 256 --log_every 16 --ema_enable 0 --warmup_steps 8".split(),
    ]
    train.main()
    optim_zero1.ShardedSplitMuonH.step = orig_opt_step
    held_path = str(work / "held.jsonl.gz")
    rk_by_id = {m["id"]: m["repo_key"] for m in json.loads((work / "held_meta.json").read_text())}
    sessions = read_sessions(held_path, None)
    mine = assign(sessions, 1)[0]
    M_prep = load_model(str(recipe), str(out), torch.device("cpu"))
    prep_masks = []
    for idx in mine:
        s = sessions[idx]
        text = s["text"]
        ids = list(M_prep.tokenize(text))
        off = decode_offsets(M_prep, ids, text)
        assert off is not None and len(off) == len(ids)
        spans = assistant_spans(text)
        mo = model_output_mask(text, off, spans)
        tcs = tool_call_spans(text, spans)
        mt = mo & model_output_mask(text, off, tcs) if tcs else np.zeros(len(ids), bool)
        ags = tool_args_spans(text, tcs)
        ma = mt & model_output_mask(text, off, ags) if ags else np.zeros(len(ids), bool)
        ab = span_bytes(text, tool_args_spans(text, tcs))
        prep_masks.append((s["id"], rk_by_id[s["id"]], len(ids), ma, int(ab)))
    del M_prep

    per_repo = []
    orig_token_bits = nbpb.token_bits

    def rec_token_bits(M, ids, device, max_window=None):
        b = orig_token_bits(M, ids, device, max_window=max_window)
        k = len(per_repo)
        sid, rk, n_ids, ma, ab = prep_masks[k]
        assert len(ids) == n_ids
        ok = ~np.isnan(b)
        per_repo.append({
            "id": sid,
            "repo_key": rk,
            "tokens": int(n_ids),
            "bits_args": float(b[ok & ma].sum()),
            "bytes_args": int(ab),
        })
        return b

    nbpb.token_bits = rec_token_bits
    r = worker(
        str(recipe), str(out), held_path, 0, 1, None,
        device=torch.device("cpu"), max_window=256, stateless=True,
    )
    nbpb.token_bits = orig_token_bits

    assert r["causal"]["ok"] and r["stateless"]["ok"]
    assert not r["roundtrip_failures"] and not r["offset_failures"]
    assert len(sched) == 96 and len(per_repo) == 24
    assert sum(p["bytes_args"] for p in per_repo) == r["bytes_args"]
    assert math.isclose(sum(p["bits_args"] for p in per_repo), r["bits_args"], rel_tol=0.0, abs_tol=1e-9)

    ts = json.loads((out / "config.json").read_text())["train_summary"]
    assert ts["steps"] == 96 and ts["total_tokens"] == 98304
    metric = {
        "arm": arm,
        "seed": seed,
        "bpb_args": r["bits_args"] / r["bytes_args"],
        "bits_args": r["bits_args"],
        "bytes_args": r["bytes_args"],
        "bpb_model": r["bits"] / r["bytes"],
        "scored_tokens": r["tokens"],
        "train_tokens": ts["total_tokens"],
        "steps": len(sched),
        "mean_lr": float(np.mean([x[0] for x in sched])),
        "final_lr": float(sched[-1][0]),
        "schedule": sched,
        "per_repo": per_repo,
    }
    (out / "metric.json").write_text(json.dumps(metric, indent=2) + "\n")
else:
    a, b, src, work = map(Path, sys.argv[1:5])
    unit_check = verify_schedule_math(a, b)
    if not (work / "fixture.json").exists():
        if work.exists():
            shutil.rmtree(work)
        work.mkdir(parents=True)
        meta = build_fixture(src, a, work)
    else:
        meta = json.loads((work / "fixture.json").read_text())

    result = {"schedule_unit": unit_check, "fixture": meta, "pairs": {}}
    for seed, arms in [(5397, ["A", "B", "A2"]), (5398, ["B", "A"])]:
        rows = {}
        for arm in arms:
            out = work / f"{seed}-{arm}"
            log = work / f"{seed}-{arm}.log"
            if not (out / "metric.json").exists():
                if out.exists():
                    shutil.rmtree(out)
                with log.open("w") as f:
                    subprocess.run(
                        [sys.executable, "-IB", __file__, "one", b if arm == "B" else a, work, out, str(seed), arm],
                        check=True,
                        stderr=subprocess.STDOUT,
                        stdout=f,
                    )
            rows[arm] = json.loads((out / "metric.json").read_text())
            print(seed, arm, f"{rows[arm]['bpb_args']:.9f}", flush=True)

        assert len({(work / f"{seed}-{arm}" / "custom_tok.json").read_bytes() for arm in rows}) == 1
        assert rows["A"]["bytes_args"] == rows["B"]["bytes_args"]
        assert rows["A"]["steps"] == rows["B"]["steps"] == 96
        # Steps 1..21 are warmup + stable plateau (t_frac <= 0.22); steps 22..96 have 0 < cd_prog < 1 via midpoint t_frac
        lrs_a = [x[0] for x in rows["A"]["schedule"]]
        lrs_b = [x[0] for x in rows["B"]["schedule"]]
        assert all(math.isclose(x, y, rel_tol=1e-14) for x, y in zip(lrs_a[:21], lrs_b[:21]))
        assert all(y < x for x, y in zip(lrs_a[21:], lrs_b[21:]))
        if "A2" in rows:
            assert rows["A2"]["bpb_args"] == rows["A"]["bpb_args"]
        ci = paired_repo_ci(rows["A"]["per_repo"], rows["B"]["per_repo"])
        summary = {
            "delta_bpb_args_B_minus_A": rows["B"]["bpb_args"] - rows["A"]["bpb_args"],
            "delta_bits_args_B_minus_A": rows["B"]["bits_args"] - rows["A"]["bits_args"],
            **ci,
            "arms": {
                k: {kk: vv for kk, vv in v.items() if kk not in ("schedule", "per_repo")}
                for k, v in rows.items()
            },
        }
        result["pairs"][str(seed)] = summary
    (work / "results.json").write_text(json.dumps(result, indent=2) + "\n")
    print("DONE", json.dumps({k: v["delta_bpb_args_B_minus_A"] for k, v in result["pairs"].items()}), flush=True)
