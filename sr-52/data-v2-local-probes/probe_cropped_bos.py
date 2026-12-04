"""Paired 2-seed unseen-repo test of Eval-Exact Cropped-BOS under exact nanotb.bpb + nanotb.score windowing."""
import json
import math
import sys
import time
import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, "/task")
sys.path.insert(0, "/tmp/sr52-argprefix/sr-52/inkling2-nextt-1pass-60m")
import nanotb.bpb as BPB
import nanotb.score as SC
from nanotb.appl import decode_offsets
import screen as S


def build_cropped_bos_experiment(T: int = 256, warm: int = 64):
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
    assert len(repo_keys) >= 60
    unseen_repos = [rk for rk in repo_keys[:28]]
    seen_repos = [rk for rk in repo_keys[28:100]]
    assert set(unseen_repos).isdisjoint(set(seen_repos))

    seen_doc_idxs = [idx for rk in seen_repos for idx in by_repo[rk][:3]]
    unseen_doc_idxs = [idx for rk in unseen_repos for idx in by_repo[rk][:2]]

    sub_offs = src_offs[np.asarray(seen_doc_idxs, dtype=np.int64)]
    ctok = S.TR.fit_copy_tokenizer(
        src_toks, sub_offs, src_dec,
        target_vocab=2048, fit_docs=min(80, len(sub_offs)), seed=42,
        slice_toks=2048, max_mb=4.0, tc_frac=0.10,
    )
    tagger = S.TR.ToolArgsTokenTagger(ctok)
    pb_lens = np.array([len(b) for b in ctok.pb], dtype=np.int64)
    bos_id = int(ctok.bos_id)
    eos_id = int(ctok.eos_id)

    wins_stock = []
    wins_cbos = []
    for s_idx in seen_doc_idxs:
        slo, shi = int(src_offs[s_idx, 0]), int(src_offs[s_idx, 1])
        body, has_bos, _ = src_dec.decode_body(src_toks, slo, min(shi, slo + 10000))
        if not body:
            continue
        txt = ("<|begin_of_text|>" if has_bos else "") + body
        ids = np.asarray(ctok.encode(txt), dtype=np.int64)
        if len(ids) < T + 8:
            continue
        cats = tagger.tag_session_slice(ids, 0, len(ids))
        rng = np.random.default_rng([5297, int(s_idx)])
        starts = 1 + rng.choice(len(ids) - T, size=min(2, 144 - len(wins_stock), len(ids) - T), replace=False)
        for lo in starts:
            w_ids = ids[lo : lo + T].copy()
            w_cats = cats[lo : lo + T].copy()
            assert w_ids[0] != bos_id
            w_ids_cbos = w_ids.copy()
            w_ids_cbos[0] = bos_id
            # Exact supervised targets [warm:T] and categories are 100% identical; only position 0 anchor differs!
            assert np.array_equal(w_ids[warm:], w_ids_cbos[warm:])
            wins_stock.append((w_ids, w_cats))
            wins_cbos.append((w_ids_cbos, w_cats))
        if len(wins_stock) >= 144:
            break

    val_wins = []
    for s_idx in unseen_doc_idxs:
        slo, shi = int(src_offs[s_idx, 0]), int(src_offs[s_idx, 1])
        body, has_bos, _ = src_dec.decode_body(src_toks, slo, min(shi, slo + 10000))
        if not body:
            continue
        txt = ("<|begin_of_text|>" if has_bos else "") + body
        ids = np.asarray(ctok.encode(txt), dtype=np.int64)
        if len(ids) < T + 8:
            continue
        cats = tagger.tag_session_slice(ids, 0, len(ids))
        for lo in (1, max(1, (len(ids) - T) // 2)):
            if lo + T <= len(ids):
                val_wins.append((ids[lo : lo + T].copy(), cats[lo : lo + T].copy()))
            if len(val_wins) >= 48:
                break
        if len(val_wins) >= 48:
            break

    # Build judge-exact evaluation sessions using nanotb.bpb.plan + nanotb.score!
    class TokStub:
        def __init__(self, tok):
            self.tok = tok
            self.bos_id = int(tok.bos_id)
        def tokenize(self, s):
            return self.tok.encode(s)
        def detokenize(self, seq):
            return self.tok.decode(seq)

    stub = TokStub(ctok)
    L_win = T - 1  # exact bpb.window_len when M.context == T and M.bos_id is not None!
    judge_windows = []  # list of (x_padded_T, pred_pos_arr, tgt_ids_arr)
    judge_arg_bytes = 0
    judge_arg_toks = 0
    judge_k0_toks = 0
    judge_kpos_toks = 0
    n_eval_docs = 0

    for s_idx in unseen_doc_idxs:
        slo, shi = int(src_offs[s_idx, 0]), int(src_offs[s_idx, 1])
        # Full session up to 10,000 source tokens; ensure complete tool_call closure by decoding whole doc if <=24000!
        body, has_bos, _ = src_dec.decode_body(src_toks, slo, shi)
        if not body:
            continue
        txt = ("<|begin_of_text|>" if has_bos else "") + body
        ids_list = stub.tokenize(txt)
        assert stub.detokenize(ids_list) == txt
        ids_arr = np.asarray(ids_list, dtype=np.int64)
        off = decode_offsets(stub, ids_list, txt)
        spans = SC.assistant_spans(txt)
        tcs = SC.tool_call_spans(txt, spans)
        ags = SC.tool_args_spans(txt, tcs)
        if not ags:
            continue
        ma = SC.model_output_mask(txt, off, spans) & SC.model_output_mask(txt, off, tcs) & SC.model_output_mask(txt, off, ags)
        ab = SC.span_bytes(txt, ags)
        if ab <= 0 or not np.any(ma):
            continue
        n_eval_docs += 1
        judge_arg_bytes += int(ab)
        judge_arg_toks += int(ma.sum())

        for w_k, (lo, hi, s_from, prepend) in enumerate(BPB.plan(len(ids_arr), L_win, bos_id, int(ids_arr[0]))):
            off_p = 1 if prepend else 0
            s_eff = max(s_from, lo + 1 - off_p)
            if s_eff >= hi:
                continue
            scored_mask = ma[s_eff:hi]
            if not np.any(scored_mask):
                continue
            rel = np.flatnonzero(scored_mask)
            if w_k == 0:
                judge_k0_toks += len(rel)
            else:
                judge_kpos_toks += len(rel)
            x_row = np.full(T, eos_id, dtype=np.int64)
            seg_len = hi - lo
            if prepend:
                x_row[0] = bos_id
                x_row[1 : 1 + seg_len] = ids_arr[lo:hi]
            else:
                x_row[:seg_len] = ids_arr[lo:hi]
            pred_pos = (s_eff - lo + off_p - 1) + rel
            tgt_ids = ids_arr[s_eff + rel]
            judge_windows.append((x_row, pred_pos.astype(np.int64), tgt_ids.astype(np.int64), int(w_k > 0)))

    payload = dict(
        vocab_size=int(ctok.vocab_size),
        bos_id=bos_id,
        eos_id=eos_id,
        pb_lens=pb_lens,
        val_wins=val_wins,
        judge_windows=judge_windows,
        judge_arg_bytes=judge_arg_bytes,
    )
    stats = dict(
        train_wins=len(wins_stock),
        eval_docs=n_eval_docs,
        judge_wins=len(judge_windows),
        judge_arg_bytes=judge_arg_bytes,
        judge_arg_toks=judge_arg_toks,
        judge_k0_toks=judge_k0_toks,
        judge_kpos_toks=judge_kpos_toks,
    )
    return payload, stats, dict(stock_mid_crop=wins_stock, cropped_bos=wins_cbos)


@torch.no_grad()
def eval_judge_exact(wrapper, judge_windows, judge_arg_bytes: int):
    wrapper.eval()
    W = wrapper.base.lm_head.weight.float()
    ln2 = math.log(2.0)
    tot_bits = 0.0
    k0_bits = 0.0
    kpos_bits = 0.0
    kpos_toks = 0
    for i in range(0, len(judge_windows), 16):
        chunk = judge_windows[i : i + 16]
        ids_2d = np.stack([w[0] for w in chunk], axis=0)
        B, T = ids_2d.shape
        h = wrapper.hidden(torch.from_numpy(ids_2d)).view(B, T, -1)
        for b, (_, pred_pos, tgt_ids, is_kpos) in enumerate(chunk):
            logits = F.linear(h[b].index_select(0, torch.from_numpy(pred_pos)), W).float()
            nll = float(F.cross_entropy(logits, torch.from_numpy(tgt_ids), reduction="sum").double().item())
            bits = nll / ln2
            tot_bits += bits
            if is_kpos:
                kpos_bits += bits
                kpos_toks += len(tgt_ids)
            else:
                k0_bits += bits
    wrapper.train()
    return dict(
        judge_bpb=tot_bits / judge_arg_bytes,
        kpos_bpt=kpos_bits / max(1, kpos_toks),
    )


def main():
    t0 = time.perf_counter()
    p, stats, arms = build_cropped_bos_experiment(T=256, warm=64)
    print("SETUP_STATS", json.dumps(stats), f"({time.perf_counter()-t0:.2f}s)", flush=True)

    v2_lut = np.array([0.11, 0.04, 0.28, 0.20, 0.28, 0.36, 1.24, 0.96, 0.42], dtype=np.float32)

    def v2_weight_rule(w_np, cat_tgt_flat, valid_flat, shape):
        return v2_lut[cat_tgt_flat] * valid_flat.astype(np.float32)

    for seed in (397, 503):
        plan = np.random.default_rng(seed + 900).integers(len(arms["stock_mid_crop"]), size=(64, 4))
        base_bpb = None
        for arm_name, wins in arms.items():
            t_a = time.perf_counter()
            out_box = []

            def cb(model, payload):
                out_box.append(eval_judge_exact(model, payload["judge_windows"], payload["judge_arg_bytes"]))

            step0, seen_bpb, val_bpb, _ = S.run_arm(
                S.ARMS_12L[0]._replace(steps=64),
                seed,
                dict(p, train_wins=wins, batch_plan=plan, train_warmup=64, weight_rule=v2_weight_rule),
                after_train=cb,
            )
            jb = out_box[0]["judge_bpb"]
            kp = out_box[0]["kpos_bpt"]
            if arm_name == "stock_mid_crop":
                base_bpb = jb
            print(
                "RESULT",
                json.dumps(dict(
                    seed=seed,
                    arm=arm_name,
                    judge_bpb=round(jb, 6),
                    delta_vs_stock=round(jb - base_bpb, 6),
                    kpos_bpt=round(kp, 6),
                    step0_loss=round(step0, 6),
                    dt_s=round(time.perf_counter() - t_a, 2),
                )),
                flush=True,
            )


if __name__ == "__main__":
    main()
