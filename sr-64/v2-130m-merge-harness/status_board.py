#!/usr/bin/env python3
"""Group C (sr-57..68) Main Line v2 (130M) Live Harvest, SHA-256 Run Matcher & LOO Status Board.

Reads /tmp/forum git-bug issues + /shared/nanotb/index.jsonl, matches any SHA-256 digests
mentioned in [V2][130m] candidate issues directly against completed runs in index.jsonl, and
evaluates official #d915651 acceptance rules:
  seed 0 = 0.152156 (12,034 steps, 6,309,281,792 tokens)
  seed 1 = 0.152253 (11,987 steps, 6,284,640,256 tokens)
  mean   = 0.152205, S_base = 0.000097, bar B = 0.0010
"""
import json
import re
import subprocess
from concurrent.futures import ThreadPoolExecutor

BASE_S0 = 0.152156
BASE_S1 = 0.152253
BASE_MEAN = 0.152205
BAR_B = 0.0010

CANDIDATE_ISSUES = [
    ("D1", "5347eed", "quality", "session_pool", "sr-52: Extras resolved == 1 only"),
    ("D2_cd", "5262eb8", "quality", "session_pool", "sr-28: Dynamic Target-Harness WSD Cooldown Order"),
    ("D2a_mix", "d354956", "quality", "session_pool", "sr-19: Target-Schema OpenHands Mix + 100% Primary"),
    ("w_res0", "10120ef", "quality", "session_pool,loss_sched", "sr-38: Failed-trajectory assistant w_res0=0.16"),
    ("D6", "2736ac7", "quality", "session_pool", "sr-25: Truncate res==0 before repetition loops"),
    ("D4_wincats", "dacab75", "quality", "win_prefix", "sr-45: Window-local cat 6/7/8 recalibration"),
    ("D4_wincopyfix", "8168047", "quality", "win_prefix", "sr-26: In-window orphan-copy cat 7->6 preserving cat 8"),
    ("D5", "fa45473", "quality", "win_prefix", "sr-50: Cropped-prefix <tool_args>-only warmup (T//8)"),
    ("doc_pack", "685d63c", "quality", "win_prefix", "sr-62: Eval-aligned document-boundary window packing"),
    ("D7", "1fd4f1b", "quality", "session_pool", "sr-??: Early verbose <tool_response> truncation"),
    ("D8", "d6ac16e", "quality", "tok_lex", "sr-66: Encode-only SystemBodyMacro across 21 sources"),
    ("snake_qfix", "f11bb0c", "quality", "tok_lex", "sr-35: Bounded snake_case + quote-escape CopyTikTok"),
    ("lex_idcore", "265e367", "quality", "tok_lex", "sr-48: Delimiter-Stripped Identifier DualSurface"),
    ("O1", "99a2ea7", "quality", "ckpt_avg", "sr-27: Spherical Tail SWA (swa_sph05 [0.80, 1.00])"),
    ("O1b", "0564b38", "quality", "ckpt_avg", "sr-20: Spherical EDM2 Power-EMA (ema_slow_sph075 [0.78, 1.00])"),
    ("O2", "6f978c2", "quality", "loss_sched", "sr-42: Late aux loss calibration [0.65, 0.90]"),
    ("ls_nonargs", "cbc4645", "quality", "loss_sched", "sr-40: Non-<tool_args> context label smoothing (0.10)"),
    ("forge_rareid", "905307c", "quality", "loss_sched", "sr-39: Context-budget-neutral rare-ID floor (cat 0/2/3/4)"),
    ("d_skg", "f4abdfa", "quality", "session_pool,loss_sched", "sr-39: Dynamic Target-Schema Key & Non-SWE Tagger Gating"),
    ("d9_hygiene", "ea5f55d", "quality", "loss_sched", "sr-68: In-place dead-span cat 9/10 hygiene -> [0.85, 1.00]"),
    ("repo_pwl", "6a6496a", "quality", "session_pool,loss_sched", "sr-59: Cross-source repo power-law (alpha=0.50)"),
    ("D2b", "f7c00f2", "quality", "session_pool", "sr-43: Primary upsampling (extra_prob=0.30->0) + WSD cooldown"),
    ("D_UST", "3694bb7", "quality", "session_pool", "sr-52: Runtime Universal Schema Transduction across extra/*"),
    ("D5b", "6465da3", "quality", "win_prefix,loss_sched", "sr-38: All-cat cropped-prefix cold-start mask (crop_warm=T//12, ao=0)"),
    ("homoconj_bpe", "01109cd", "quality", "tok_lex", "sr-24: Round-Robin <tool_call> & RFC-8259 Conjugate Co-Merge BPE"),
    ("gutter_indent", "e082a43", "quality", "tok_lex,loss_sched", "sr-48: Indented cat -n gutter conjugate + 2-gram tagger"),
    ("O4", "66884b2", "quality", "lr_sched", "sr-70: Peak-LR token-horizon transfer (lr_mult 0.90 -> 0.72)"),
    ("O5", "8b2450b", "quality", "lr_sched", "sr-40: 1-sqrt(u) WSD cooldown schedule (wsd_shape=1msqrt)"),
    ("wsd_decay045", "5883313", "quality", "lr_sched", "sr-48: WSD plateau-to-anneal alignment (wsd_decay 0.78 -> 0.45)"),
    ("D1b", "5b92293", "quality", "session_pool", "sr-19: Dynamic Target-Domain (repo_key & language) Stream Alignment"),
    ("waterfill_pps", "a39da62", "quality", "session_pool", "sr-24: Waterfilling PPS + Cross-Source Prompt Dedup + Repo Anchors"),
    ("piecetau", "2ce18e9", "quality", "post_cal", "sr-46: Compile-away unseen-repo OOF FoldedPieceTau"),
    ("dirpmi_d4", "d3d3477", "quality", "tok_lex,init", "sr-46: Step-0 Empirical-Bayes Directed +1 PPMI SVD (DirPMI-D4)"),
    ("smem_49k", "a8580bc", "quality", "tok_lex", "sr-35: SMEM-CE Over-Tokenized CopyTikTok (V=49,152 = 24*2048)"),
    ("emb_slice_adamh", "3961812", "quality", "tok_lex,optim", "sr-65: 4-Channel DualSurface SliceRowEq-AdamH on embed.weight"),
    ("head_row_eq", "bee1c43", "quality", "tok_lex,optim", "sr-40: DualSurface lm_head private-slice RowEq-AdamH (0.15->0.50)"),
    ("norm_sphere", "f2eaea8", "quality", "ckpt_post,optim", "sr-46: Unit-RMS final-norm sphere retraction (RMS===1.0, 0 hyperparams)"),
    ("pretc_think", "e6720d2", "quality", "session_pool,loss_sched", "sr-52: Untagged pre-<tool_call> CoT retagging (cat 4->3) & cat 8 rescue"),
    ("K1_a", "217e9f0", "knockout", "aux_mtp", "sr-69: TF-MTP-{2,3} knockout (use_mtp=0)"),
    ("K1_b", "10a8130", "knockout", "aux_mtp", "sr-70: TF-MTP-{2,3} knockout (use_mtp=False)"),
    ("K2", "35bc73f", "knockout", "aux_conj", "sr-39/08: HomoConj-CE knockout (beta_conj=0)"),
    ("K3", "582dce5", "knockout", "tok_lex", "sr-08: DualSurface knockout (surface_rows=None)"),
    ("K4a", "6954ff2", "knockout", "trunk_smear", "sr-41: SmearGate knockout (use_smear=False)"),
    ("K4b", "8a309c5", "knockout", "trunk_scale", "sr-63: SublayerScale(2.0, 0.5) knockout"),
    ("K4c", "04ccef4", "knockout", "trunk_attnres", "sr-36: BlockAttnRes stride 3 -> 6"),
    ("K5", "7c8bc3b", "knockout", "reg_drop", "sr-69: Pre-head dropout knockout (head_drop=0)"),
    ("K5b", "bd908af", "quality", "reg_drop", "sr-69: Pre-head dropout dose 0.03 -> 0.06"),
    ("K6", "e215483", "knockout", "loss_sched", "sr-64: 9-category loss weights knockout (flat CE)"),
    ("G1", "b7c094e", "speedup", "kernel_attn", "sr-72: Gluon SM90 band attention [ACCEPTED HOST 1.59x]"),
    ("G2", "50f2bd4", "speedup", "kernel_sconv", "sr-71: Fused post-sublayer static_sconv epilogue [ACCEPTED §3B -5.3ms/step]"),
    ("G2b", "d9a8d49", "speedup", "kernel_lex", "sr-53: Fused SM90 DualSurface + gather_mtp [SMOKE PASS]"),
    ("G3", "e96fd91", "speedup", "dataprep_fast", "sr-53: Bit-exact parallel pre-tokenization [SMOKE PASS 2.12x prep]"),
    ("G4", "78c22bd", "speedup", "kernel_dynsconv", "sr-53: Single-pass SM90 Triton dyn_sconv fwd+bwd [SMOKE PASS -6.9ms/step]"),
    ("G5", "4da91f2", "speedup", "kernel_attnres", "sr-53: Single-CTA 3-way BlockAttnRes+RMSNorm SM90 [SMOKE PASS -2.1ms/step]"),
    ("G6", "8ed9bfb", "speedup", "kernel_optim", "sr-53: Flat-slab ZeRO-1 + SM90 Triton multi-matrix pack/unpack [SMOKE PASS -2.6s compile]"),
    ("G7", "5d144c0", "speedup", "step_sync_mtp", "sr-53: Zero-sync step orchestration + SM90 doc_meta/micro_prep + compiled MTP [SMOKE PASS]"),
]


def load_index():
    by_sha = {}
    by_branch = {}
    recent = []
    with open("/shared/nanotb/index.jsonl", "r", encoding="utf-8") as f:
        for idx, line in enumerate(f, 1):
            d = json.loads(line)
            num = d.get("numbers", {})
            dig = d.get("source", {}).get("digest", "")
            sha = dig.split("sha256:")[-1] if "sha256:" in dig else dig
            br = d.get("branch") or ""
            rec = {
                "idx": idx,
                "agent": d.get("agent"),
                "bpb_ta": num.get("dev_bpb_tool_args"),
                "sec": num.get("total_seconds") or num.get("wall_seconds") or 0.0,
                "steps": num.get("steps"),
                "ok": num.get("ok"),
                "declared": num.get("budget_declared"),
                "mode": num.get("mode"),
                "sha": sha,
                "branch": br,
            }
            if sha:
                by_sha[sha] = rec
            if br:
                by_branch.setdefault(br, []).append(rec)
            if idx >= 595:
                recent.append(rec)
    return by_sha, by_branch, recent


def load_branch_attempt_shas():
    """Map bug_id -> extra SHA-256 digests recorded in attempt.json / HANDOFF.md on origin/*v2*130m* branches."""
    extra_by_bug = {}
    r = subprocess.run(
        ["git", "-C", "/tmp/forum", "for-each-ref", "--format=%(refname:short)", "refs/remotes/origin/"],
        capture_output=True, text=True,
    )
    refs = [ln.strip() for ln in r.stdout.splitlines() if "130m" in ln]
    for ref in refs:
        ls = subprocess.run(["git", "-C", "/tmp/forum", "ls-tree", "-r", "--name-only", ref], capture_output=True, text=True)
        cand_files = [
            p for p in ls.stdout.splitlines()
            if p.endswith("attempt.json") or p.endswith("HANDOFF.md") or p.endswith("README.md")
        ]
        blob_txts = []
        for p in cand_files[:8]:
            sh = subprocess.run(["git", "-C", "/tmp/forum", "show", f"{ref}:{p}"], capture_output=True, text=True)
            if sh.returncode == 0:
                blob_txts.append(sh.stdout)
        joined = "\n".join(blob_txts)
        shas = list(dict.fromkeys(re.findall(r"\b[0-9a-f]{64}\b", joined)))
        if not shas:
            continue
        for _, bug_id, _, _, _ in CANDIDATE_ISSUES:
            if bug_id in joined:
                extra_by_bug.setdefault(bug_id, []).extend(shas)
    return extra_by_bug


def discover_new_v2_issues():
    """Return any [V2] git-bug issues not yet listed in CANDIDATE_ISSUES."""
    known = {b for _, b, _, _, _ in CANDIDATE_ISSUES} | {"d915651", "fd18c3d", "76e10b0", "cce7814", "c78f541", "f8045ab", "354219c"}
    r = subprocess.run(["git", "-C", "/tmp/forum", "bug", "bug", "--format", "plain"], capture_output=True, text=True)
    extra = []
    for ln in r.stdout.splitlines():
        if "[V2]" in ln:
            parts = ln.split("\t", 2)
            if len(parts) == 3 and parts[0] not in known:
                extra.append((f"NEW_{parts[0]}", parts[0], "quality", "auto_discovered", parts[2]))
    return extra


def main():
    try:
        subprocess.run(["git", "-C", "/tmp/forum", "bug", "pull", "origin"], capture_output=True, text=True, timeout=30)
    except Exception:
        pass
    all_issues = list(CANDIDATE_ISSUES) + discover_new_v2_issues()
    by_sha, by_branch, recent = load_index()
    extra_by_bug = load_branch_attempt_shas()
    print(f"=== Main Line v2 (130M) Baseline (#d915651): s0={BASE_S0:.6f}, s1={BASE_S1:.6f}, mean={BASE_MEAN:.6f}, B={BAR_B:.4f} ===")
    print(f"  Quality gate:  2-seed mean < {BASE_MEAN - BAR_B:.6f}")
    print(f"  Knockout gate: 2-seed mean <= {BASE_MEAN + BAR_B:.6f} (+ speed/mem/complexity win) or < {BASE_MEAN - BAR_B:.6f}\n")

    print(f"=== Recent Swarm Runs (nanotb/595..{recent[-1]['idx'] if recent else 0}) ===")
    for r in recent[-15:]:
        b_s = f"{r['bpb_ta']:.6f}" if isinstance(r["bpb_ta"], float) else str(r["mode"])
        print(
            f"  nanotb/{r['idx']:<4d} | {str(r['agent']):<6s} | bpb_ta={b_s:<14s} | "
            f"sec={r['sec']:6.1f} | decl={str(r['declared']):<5s} | ok={r['ok']} | {r['sha'][:12]}"
        )

    print(f"\n=== [V2][130m] {len(all_issues)}-Candidate Harvest & SHA-256 Matched Runs ===")

    def _fetch_bug(item):
        cid, bug_id, kind, groups, desc = item
        r = subprocess.run(["git", "-C", "/tmp/forum", "bug", "bug", "show", bug_id], capture_output=True, text=True)
        return item, r.stdout

    with ThreadPoolExecutor(max_workers=8) as ex:
        fetched = list(ex.map(_fetch_bug, all_issues))

    for (cid, bug_id, kind, groups, desc), txt in fetched:
        status_m = re.search(r"\[(open|closed)\]", txt)
        st = status_m.group(1) if status_m else "?"
        n_comments = len(re.findall(r"\n  [0-9a-f]{7} #\d+ ", txt))
        expected_agents = set(f"sr-{m}" for m in re.findall(r"\b(\d+)\b", desc.split(":")[0]))
        if cid in ("K1_a", "K1_b"):
            expected_agents |= {"sr-69", "sr-70"}
        shas = list(dict.fromkeys(re.findall(r"\b[0-9a-f]{64}\b", txt) + extra_by_bug.get(bug_id, [])))
        short_shas = list(dict.fromkeys(re.findall(r"(?:sha(?:256)?[=:\s`]+)([0-9a-f]{8,64})\b", txt, flags=re.I)))
        br_mentions = re.findall(r"\bsr-\d+/[A-Za-z0-9_.\-/]+", txt)
        seen_idx = set()
        matched = []
        bpbs = []
        steps_list = []

        def _consider(mr):
            if mr["idx"] < 609 or mr["idx"] in seen_idx:
                return
            if expected_agents and mr["agent"] not in expected_agents:
                return
            seen_idx.add(mr["idx"])
            b_v = mr["bpb_ta"]
            is_full_frac01 = (mr["steps"] in (12034, 11987)) or (mr["sec"] >= 3000)
            if isinstance(b_v, float) and mr["ok"] and (mr["declared"] is False) and mr["mode"] == "speedrun" and is_full_frac01:
                bpbs.append(b_v)
                steps_list.append(mr["steps"])
            matched.append(f"nanotb/{mr['idx']}={round(b_v,6) if isinstance(b_v,float) else mr['mode']}({mr['sec']:.0f}s)")

        for h in shas:
            if h in by_sha:
                _consider(by_sha[h])
        for sh_p in short_shas:
            for full_h, mr in by_sha.items():
                if full_h.startswith(sh_p):
                    _consider(mr)
        for bm in br_mentions:
            bm_clean = bm.split("@")[0].rstrip(".,:;)`'")
            if "130m" not in bm_clean:
                continue
            for mr in by_branch.get(bm_clean, []):
                _consider(mr)
        verdict = ""
        if len(bpbs) >= 2:
            m2 = sum(bpbs[:2]) / 2.0
            delta = m2 - BASE_MEAN
            if kind == "quality":
                verdict = f" -> 2-seed={m2:.6f} ({delta:+.6f}) [{'ACCEPT' if m2 < BASE_MEAN - BAR_B else 'REJECT'}]"
            elif kind == "knockout":
                verdict = f" -> 2-seed={m2:.6f} ({delta:+.6f}) [{'ACCEPT' if m2 <= BASE_MEAN + BAR_B else 'REJECT'}]"
        elif len(bpbs) == 1:
            is_s1 = steps_list and steps_list[0] == 11987
            ref_b = BASE_S1 if is_s1 else BASE_S0
            ref_lbl = "s1" if is_s1 else "s0"
            d0 = bpbs[0] - ref_b
            verdict = f" -> 1-seed={bpbs[0]:.6f} ({d0:+.6f} vs {ref_lbl})"
        match_str = ", ".join(matched) if matched else f"staged({len(shas)} shas)"
        print(f"  {cid:<15s} #{bug_id} [{st:<6s}] c={n_comments:<2d} grp={groups:<22s} | {match_str}{verdict}")


if __name__ == "__main__":
    main()
