"""Stage-2 Progressive Additivity & Interaction Verification (`sr-10/exp08`)
on top of Stage-1 `2/2`-seed winners (`C0 = 2.68843`, `C2 = 2.65718`, `C8 = 2.66582`, `C7 = 2.68255`):

  S1_subscale_only              : `C0` + pure `SublayerScale(2.0, 0.5)` (`down_r=1.0`, `sr-16`/`sr-50` clean isolation)
  S2_c2_plus_msar12             : `C2 (RepoSqrt-ArgsLSE0)` + `C8 (Boundary-MSAR-12)` [Progressive Step 2]
  S2b_blend75_plus_msar12       : `RepoSqrt-ArgsBlend75-LSE0 (0.75*log_pa + 0.25*log_pall)` + `C8 (Boundary-MSAR-12)`
  S3_c2_msar12_lexmix4          : `C2` + `C8` + `C7 (BoundaryLexMixV-4)` [Progressive Step 3]
  S3b_blend75_msar12_lexmix4    : `ArgsBlend75-LSE0` + `C8` + `C7`
  S4_c2_msar12_lexmix4_subscale : `C2` + `C8` + `C7` + `SublayerScale(2.0, 0.5)` [Progressive Step 4]

Strict 2/2-seed progressive acceptance gate: Step k is retained ONLY if it beats Step k-1 on 2/2 seeds!
"""
import json
import math
import multiprocessing as mp
import os
import sys
import time

os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

sys.path.insert(0, "/workspace/exp08_ablate")
import run_stage1_screen as S1


def _init_w():
    S1._init_worker()
    print(f"[worker pid={os.getpid()}] initialized", flush=True)


def run_arm_s2(task):
    arm_name, kw = task
    # Support `prior_mode == "args_blend75"` seamlessly by monkey-patching or computing inside wrapper
    if kw.get("prior_mode") == "args_blend75":
        np = S1._G["np"]
        torch = S1._G["torch"]
        bundle = S1._G["bundle"]
        V = int(bundle["V"])
        cnt_all_sq = bundle["cnt_all_sqrt_repo"].numpy()
        cnt_args_sq = bundle["cnt_args_sqrt_repo"].numpy()
        alpha = 0.5
        p_args = (cnt_args_sq + alpha) / (cnt_args_sq.sum() + alpha * V)
        p_all = (cnt_all_sq + alpha) / (cnt_all_sq.sum() + alpha * V)
        v64 = (0.75 * np.log(p_args) + 0.25 * np.log(p_all)).astype(np.float64)
        mx = float(np.max(v64))
        lse = mx + float(np.log(np.sum(np.exp(v64 - mx))))
        blend_vec = torch.from_numpy((v64 - lse).astype(np.float32))
        # Temporarily swap cnt_args_sqrt_repo -> equivalent vector? Even cleaner: compute exact `p_blend` so `shift_lse0(1.0 * log(p_blend)) == blend_vec`!
        p_blend = np.exp(v64 - lse)
        fake_cnt = p_blend * 1e9 - alpha
        orig_cnt = bundle["cnt_args_sqrt_repo"]
        bundle["cnt_args_sqrt_repo"] = torch.from_numpy(np.maximum(0.0, fake_cnt))
        try:
            kw2 = dict(kw)
            kw2["prior_mode"] = "args_lse0"
            return S1.run_one_arm((arm_name, kw2))
        finally:
            bundle["cnt_args_sqrt_repo"] = orig_cnt
    return S1.run_one_arm((arm_name, kw))


def main():
    t0 = time.perf_counter()
    with open("/workspace/exp08_ablate/stage1_results.json") as f:
        s1_rows = json.load(f)

    arms = [
        ("S1_subscale_only",              {"use_subscale": True, "down_r": 1.0}),
        ("S2_c2_plus_msar12",             {"prior_mode": "args_lse0", "head_bias_wd": 0.0, "use_msar12": True}),
        ("S2b_blend75_plus_msar12",       {"prior_mode": "args_blend75", "head_bias_wd": 0.0, "use_msar12": True}),
        ("S3_c2_msar12_lexmix4",          {"prior_mode": "args_lse0", "head_bias_wd": 0.0, "use_msar12": True, "ve_mode": "lexmix4"}),
        ("S3b_blend75_msar12_lexmix4",    {"prior_mode": "args_blend75", "head_bias_wd": 0.0, "use_msar12": True, "ve_mode": "lexmix4"}),
        ("S4_c2_msar12_lexmix4_subscale", {"prior_mode": "args_lse0", "head_bias_wd": 0.0, "use_msar12": True, "ve_mode": "lexmix4", "use_subscale": True, "down_r": 1.0}),
    ]

    out_json = "/workspace/exp08_ablate/stage2_results.json"
    rows = {}
    if os.path.isfile(out_json):
        try:
            with open(out_json) as f:
                rows = json.load(f)
        except Exception:
            rows = {}
    todo = [(n, cfg) for (n, cfg) in arms if n not in rows]

    if todo:
        ctx = mp.get_context("spawn")
        with ctx.Pool(processes=2, initializer=_init_w) as pool:
            for arm_name, res in pool.imap_unordered(run_arm_s2, todo):
                rows[arm_name] = res
                with open(out_json, "w") as f:
                    json.dump(rows, f, indent=2)
                r1, r2 = res["101"], res["202"]
                m_args = 0.5 * (r1["test_args_bpb"] + r2["test_args_bpb"])
                m_joint = 0.5 * (r1["test_joint_args_bpb"] + r2["test_joint_args_bpb"])
                m_all = 0.5 * (r1["test_all_bpb"] + r2["test_all_bpb"])
                m_gap = 0.5 * (r1["mem_gap"] + r2["mem_gap"])
                print(
                    f"[done {time.perf_counter() - t0:5.1f}s] {arm_name:30s} | "
                    f"s101={r1['test_args_bpb']:.5f} s202={r2['test_args_bpb']:.5f} | "
                    f"mean={m_args:.5f} | joint={m_joint:.5f} | all={m_all:.4f} | gap={m_gap:+.4f} | "
                    f"tr={r1['train_s']}s ev={r1['eval_s']}s | none={r1['none_grads']}",
                    flush=True,
                )

    b1 = s1_rows["C0_exp07_base"]["101"]["test_args_bpb"]
    b2 = s1_rows["C0_exp07_base"]["202"]["test_args_bpb"]
    b_mean = 0.5 * (b1 + b2)
    c2_1 = s1_rows["C2_args_lse0_raw"]["101"]["test_args_bpb"]
    c2_2 = s1_rows["C2_args_lse0_raw"]["202"]["test_args_bpb"]
    c2_mean = 0.5 * (c2_1 + c2_2)
    print(f"\n=== EXP08 STAGE-2 PROGRESSIVE STACK SUMMARY (C0={b_mean:.5f}, C2={c2_mean:.5f}) ===", flush=True)
    for n, _ in arms:
        r1, r2 = rows[n]["101"], rows[n]["202"]
        m = 0.5 * (r1["test_args_bpb"] + r2["test_args_bpb"])
        mj = 0.5 * (r1["test_joint_args_bpb"] + r2["test_joint_args_bpb"])
        ma = 0.5 * (r1["test_all_bpb"] + r2["test_all_bpb"])
        ms = 0.5 * (r1["test_syn_bpb"] + r2["test_syn_bpb"])
        mc = 0.5 * (r1["test_cpy_bpb"] + r2["test_cpy_bpb"])
        mg = 0.5 * (r1["mem_gap"] + r2["mem_gap"])
        w0 = int(r1["test_args_bpb"] < b1) + int(r2["test_args_bpb"] < b2)
        wc2 = int(r1["test_args_bpb"] < c2_1) + int(r2["test_args_bpb"] < c2_2)
        print(
            f"  {n:30s} | mean={m:.5f} (vs C0 {m - b_mean:+.5f} [{w0}/2], vs C2 {m - c2_mean:+.5f} [{wc2}/2]) | "
            f"joint={mj:.5f} | syn={ms:.4f} cpy={mc:.4f} all={ma:.4f} gap={mg:+.4f}"
        )


if __name__ == "__main__":
    main()
