"""Paired 2-seed unseen-repo test of crop-local vs session-global c7/c8 copy tagging (0 /data/dev reads)."""
import json
from pathlib import Path
import sys
import time
import numpy as np

sys.path.insert(0, "/tmp/sr52-argprefix/sr-52/inkling2-nextt-1pass-60m")
import screen as S


def build_crop_tagged_windows(T=256):
    # Use exact same unseen/seen repo split and tokenizer fit as screen.build_windows(T=256, fresh_split=True, uniform_train=True, tile_context=64)
    p = S.build_windows(T=T, noninitial_only=True, fresh_split=True, uniform_train=True, tile_context=64)
    # Also rebuild the exact training windows WITH base role (0..6, before c7/c8) + local c7/c8 so we know true 0 vs 3 for demoted c8!
    train_dir = "/data/train"
    tok_src_path = S.M.resolve_tokenizer_path("/data/tokenizer/tokenizer.json", "/data/train/tokenizer.json")
    src_toks, src_offs = S.TR.load_source_tokens(train_dir)
    src_dec = S.TR.SourceDecoder(tok_src_path)

    re_res = S.re.compile(rb'"resolved"\s*:\s*(true|false|1|0|null)')
    re_repo = S.re.compile(rb'"repo_key"\s*:\s*"([^"]*)"')
    re_repo2 = S.re.compile(rb'"repo"\s*:\s*"([^"]*)"')
    gz_path = "/data/train/sessions.jsonl.gz"
    by_repo = S.collections.defaultdict(list)
    later = S.collections.defaultdict(list)
    with S.gzip.open(gz_path, "rb") as gf:
        for i in range(min(4500, len(src_offs))):
            line = gf.readline()
            if not line:
                break
            hdr = line[:1024]
            mr = re_res.search(hdr)
            mk = re_repo.search(hdr) or re_repo2.search(hdr)
            rv = 1 if (mr and mr.group(1) in (b"1", b"true")) else (0 if (mr and mr.group(1) in (b"0", b"false")) else -1)
            rk = mk.group(1).decode("utf-8", "ignore") if mk else ""
            L = int(src_offs[i, 1] - src_offs[i, 0])
            if rk and 600 <= L <= 24000 and rv != 0:
                if i < 1500:
                    by_repo[rk].append(i)
                else:
                    later[rk].append(i)
    prior = set(by_repo)
    by_repo = {k: v for k, v in later.items() if k not in prior}
    repo_keys = sorted(by_repo.keys(), key=lambda k: (len(by_repo[k]), k))
    seen_repos = [rk for rk in repo_keys[28:100]]
    seen_doc_idxs = [idx for rk in seen_repos for idx in by_repo[rk][:3]]
    sub_offs = src_offs[np.asarray(seen_doc_idxs, dtype=np.int64)]
    ctok = S.TR.fit_copy_tokenizer(
        src_toks, sub_offs, src_dec,
        target_vocab=2048, fit_docs=min(80, len(sub_offs)), seed=42,
        slice_toks=2048, max_mb=4.0, tc_frac=0.10,
    )
    tagger = S.TR.ToolArgsTokenTagger(ctok)

    wins_glob = []
    wins_c8 = []
    wins_c7 = []
    wins_both = []
    stats = dict(c6=0, c7=0, c8=0, demoted_c8=0, promoted_c7=0)

    for s_idx in seen_doc_idxs:
        slo, shi = int(src_offs[s_idx, 0]), int(src_offs[s_idx, 1])
        txt, _, _ = src_dec.decode_body(src_toks, slo, min(shi, slo + 10000))
        if not txt:
            continue
        ids = np.asarray(ctok.encode(txt), dtype=np.int64)
        if len(ids) < T + 8:
            continue
        glob_cats = tagger.tag_session_slice(ids, 0, len(ids))
        # Recover exact pre-copy role (0..6): run tag_session_slice with canon_lut but without copy step? Easier:
        # temporarily zero arg_pos? Even cleaner: compute role_cats by tagging with a copy of ids where cat 6->0 before bigram step isn't needed if we inspect sh_positions, OR call tagger on ids with no cat=6? No, we need cat=6!
        # Let's determine exact 0 vs 3 for any cat==8 token: cat 8 only overwrites (cat==0)|(cat==3).
        # Specifically, assistant <think> is cat 3, tool_response/other is cat 0!
        # If we temporarily set canon_lut to not match? No: if we run tag_session_slice on a slice up to first arg_pos, wait:
        # Let's compute exact role_0_6 in 15 lines using tagger's own role loop!
        n_ids = len(ids)
        role_0_6 = glob_cats.copy()
        role_0_6[role_0_6 == 7] = 6
        # Distinguish 0 vs 3 where glob_cats == 8:
        sh_pos = np.flatnonzero(ids == tagger.sh_id)
        eots = np.flatnonzero(ids == tagger.eot_id)
        think_mask = np.zeros(n_ids, dtype=bool)
        eot_ptr = 0
        for p_i in sh_pos:
            p_i = int(p_i)
            if tagger._match_role(ids, p_i, tagger.asst_ids, tagger.eh_id):
                cs = p_i + 2 + len(tagger.asst_ids)
                while eot_ptr < len(eots) and eots[eot_ptr] < cs:
                    eot_ptr += 1
                q = int(eots[eot_ptr]) if eot_ptr < len(eots) else (n_ids - 1)
                has_eot = eot_ptr < len(eots)
                be = q if has_eot else (q + 1)
                if be > cs:
                    body_ids = ids[cs:be]
                    b_raw = b"".join(tagger.pb[int(t)] for t in body_ids)
                    lens = tagger.pb_lens[body_ids]
                    last_b = np.cumsum(lens, dtype=np.int64) - 1
                    pos = 1 if b_raw.startswith(b"\n") else 0
                    if b_raw.startswith(b"<think>", pos):
                        mt = S.TR.THINK_B.match(b_raw, pos)
                        pos = mt.end() if mt else len(b_raw)
                    think_mask[cs:be] = (lens > 0) & (last_b < pos)
        role_0_6[glob_cats == 8] = np.where(think_mask[glob_cats == 8], 3, 0)

        # Verify: re-running global bigram logic on role_0_6 reproduces glob_cats 100% bit-exact!
        rng = np.random.default_rng([5297, int(s_idx)])
        starts = 1 + rng.choice(len(ids) - T, size=min(2, 144 - len(wins_glob), len(ids) - T), replace=False)
        for lo in starts:
            hi = lo + T
            w_ids = ids[lo:hi].copy()
            g_c = glob_cats[lo:hi].copy()
            r_c = role_0_6[lo:hi].copy()

            # Compute exact crop-local c7 and c8 on w_ids using r_c!
            loc_c = r_c.copy()
            arg_pos = np.flatnonzero(loc_c == 6)
            arg_pos = arg_pos[arg_pos >= 1]
            if len(arg_pos) > 0 and len(w_ids) >= 2:
                canon_ids = tagger.canon_lut[w_ids]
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
                first_q = np.full(U, len(w_ids) + 1, dtype=np.int64)
                if len(q_c) > 0:
                    np.minimum.at(first_q, u_c, q_c)
                loc_c[arg_pos[first_q[inv_arg] < i_arg]] = 7
                occ_u = np.bincount(u_c, minlength=U)
                rare_u = occ_u <= 24
                src_m = np.zeros(len(w_ids), dtype=bool)
                if len(q_c) > 0:
                    vqc = q_c[(q_c < last_i_arg[u_c]) & rare_u[u_c]]
                    src_m[vqc] = True
                    src_m[vqc + 1] = True
                loc_c[src_m & ((loc_c == 0) | (loc_c == 3))] = 8

            c8_only = g_c.copy()
            dem8 = (g_c == 8) & (loc_c != 8)
            c8_only[dem8] = r_c[dem8]

            c7_only = g_c.copy()
            pro7 = (g_c == 7) & (loc_c == 6)
            c7_only[pro7] = 6

            both_c = g_c.copy()
            both_c[dem8] = r_c[dem8]
            both_c[pro7] = 6

            stats["c6"] += int((g_c[64:] == 6).sum())
            stats["c7"] += int((g_c[64:] == 7).sum())
            stats["c8"] += int((g_c[64:] == 8).sum())
            stats["demoted_c8"] += int(dem8[64:].sum())
            stats["promoted_c7"] += int(pro7[64:].sum())

            wins_glob.append((w_ids, g_c))
            wins_c8.append((w_ids, c8_only))
            wins_c7.append((w_ids, c7_only))
            wins_both.append((w_ids, both_c))
        if len(wins_glob) >= 144:
            break

    # Bit-exact check vs p["train_wins"]
    assert len(wins_glob) == len(p["train_wins"])
    for (i1, c1), (i2, c2) in zip(wins_glob, p["train_wins"]):
        assert np.array_equal(i1, i2) and np.array_equal(c1, c2)
    return p, stats, dict(stock_global=wins_glob, local_c8_only=wins_c8, local_c7_only=wins_c7, local_both=wins_both)


def main():
    t0 = time.perf_counter()
    p, stats, arm_wins = build_crop_tagged_windows(T=256)
    print("WINDOW_STATS", json.dumps(stats), f"({time.perf_counter()-t0:.2f}s)", flush=True)

    # Use stock v2 category weights (train.py:227-236): [0.11, 0.04, 0.28, 0.20, 0.28, 0.36, 1.24, 0.96, 0.42]
    v2_lut = np.array([0.11, 0.04, 0.28, 0.20, 0.28, 0.36, 1.24, 0.96, 0.42], dtype=np.float32)

    def v2_weight_rule(w_np, cat_tgt_flat, valid_flat, shape):
        return v2_lut[cat_tgt_flat] * valid_flat.astype(np.float32)

    tiles = p["tiles"]
    for seed in (397, 503):
        plan = np.random.default_rng(seed + 900).integers(len(arm_wins["stock_global"]), size=(64, 4))
        base_tile = None
        for arm_name, wins in arm_wins.items():
            t_a = time.perf_counter()
            res = []
            def score_cb(model, payload):
                res.append(S.eval_tool_args_bpb(model, tiles, payload["pb_lens"]))
            _, seen_bpb, val_bpb, _ = S.run_arm(
                S.ARMS_12L[0]._replace(steps=64),
                seed,
                dict(p, train_wins=wins, batch_plan=plan, train_warmup=64, weight_rule=v2_weight_rule),
                after_train=score_cb,
            )
            tile_bpb = res[0]
            if arm_name == "stock_global":
                base_tile = tile_bpb
            print(
                "RESULT",
                json.dumps(dict(
                    seed=seed,
                    arm=arm_name,
                    tile_bpb=round(tile_bpb, 6),
                    delta_vs_stock=round(tile_bpb - base_tile, 6),
                    val_bpb=round(val_bpb, 6),
                    seen_bpb=round(seen_bpb, 6),
                    dt_s=round(time.perf_counter() - t_a, 2),
                )),
                flush=True,
            )


if __name__ == "__main__":
    main()
