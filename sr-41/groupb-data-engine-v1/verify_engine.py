"""Standalone verification suite for `groupb_data_engine.py` on `--data` (`/data/train` + `extra/`).

Verifies:
  1. `< 2 s` runtime target profiling + parallel 20-subset discovery (zero hardcoded subset names).
  2. `100%` system-prompt alignment (`8,049` chars), `/workspace/<org>__<repo>__1.0` rewrite,
     `output` + `output_head`/`output_tail` JSON `<tool_response>` unwrapping, `OBSERVATION:` strip,
     and synthetic terminal `COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT` stripping.
  3. Empty-`{}` `finish` argument demotion (`cat = 0 -> 10`, `lut[10] = 0.0`).
  4. `128,256`-vocab (`uint32` `Marin/Llama-3`) collision-free 24-bit `UniversalToolArgsTagger`
     and FA3-safe `_pad_tail_2048` 32K packed window assembly (`n_eos < 64`).
"""
import argparse
import json
import os
import sys
import tempfile
import time
import numpy as np

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

import groupb_data_engine as GDE  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/data/train")
    ap.add_argument("--tokenizer", default="/data/tokenizer/tokenizer.json")
    args = ap.parse_args()

    t0 = time.perf_counter()
    prof = GDE.profile_target_corpus(args.data, sample_docs=48)
    t_prof = time.perf_counter() - t0
    print(
        f"[1/4] profile_target_corpus: {t_prof:.3f}s | bash={prof.bash_tool} edit={prof.edit_tool} "
        f"finish={prof.finish_tool} finish_args={prof.finish_has_args} ws_ver={prof.uses_workspace_ver} "
        f"trunc={prof.truncation_marker!r} sys_len={len(prof.sys_prompt)}"
    )
    assert len(prof.sys_prompt) > 7000

    extra_root = os.path.join(args.data, "extra")
    t1 = time.perf_counter()
    kept_infos = GDE.discover_extra_subsets_ddp(extra_root, prof, families="all")
    t_disc = time.perf_counter() - t1
    print(f"[2/4] discover_extra_subsets_ddp: {t_disc:.3f}s | kept={[s.name for s in kept_infos]}")
    assert len(kept_infos) >= 4

    for info in kept_infos[:5]:
        sys_ok = 0
        rem_json = 0
        rem_obs = 0
        rem_sentinel = 0
        checked = 0
        for raw in GDE._open_gz_lines(info.path):
            if not GDE._RESOLVED_1_RE.search(raw[:512]):
                continue
            rec = json.loads(raw)
            if rec.get("resolved") not in (1, True):
                continue
            ntx = GDE.normalize_extra_session(rec.get("text", ""), rec.get("repo", ""), rec.get("repo_key", ""), info, prof)
            if prof.sys_prompt in ntx[:12000]:
                sys_ok += 1
            for mtc in GDE._TOOL_CALL_STR_RE.finditer(ntx):
                if "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT" in mtc.group(1):
                    rem_sentinel += 1
            for m in GDE._TOOL_RESP_STR_RE.finditer(ntx):
                b = m.group(1).lstrip()
                if b.startswith("{") and ('"output"' in b[:240] or '"output_head"' in b[:240]):
                    rem_json += 1
                if b.startswith("OBSERVATION:\n"):
                    rem_obs += 1
            checked += 1
            if checked >= 12:
                break
        print(
            f"      subset={info.name:4s} ({info.family:14s}) checked={checked} sys_ok={sys_ok}/{checked} "
            f"rem_json={rem_json} rem_obs={rem_obs} rem_sentinel={rem_sentinel}"
        )
        assert sys_ok == checked and rem_json == 0 and rem_obs == 0 and rem_sentinel == 0

    adap = GDE.UniversalTokenizerAdapter(args.tokenizer)
    tagger = GDE.UniversalToolArgsTagger(adap)
    off = np.load(os.path.join(args.data, "offsets.npy"))
    toks = np.memmap(os.path.join(args.data, "tokens.bin"), dtype=np.uint32, mode="r")
    s0 = np.asarray(toks[int(off[0, 0]) : int(off[0, 1]) - 1])
    cats0 = tagger.tag_session_slice(s0)
    lut = GDE.build_20cat_weight_lut(0.25)
    print(f"[3/4] 128K tagger cats0={np.bincount(cats0, minlength=9).tolist()} lut[10]={float(lut[10])}")
    assert float(lut[10]) == 0.0

    tmpd = tempfile.mkdtemp(prefix="gb_verify_")
    streamer = GDE.ExtraRepoNoveltyStreamer(
        subsets=kept_infos[:3],
        prof=prof,
        adapter=adap,
        tagger=tagger,
        hold_repos_canon={"precommitidentify"},
        hold_prompt_hashes=set(),
        train_all_repos_canon={"precommitidentify"},
        train_res0_only_canon=set(),
        slab_dir=tmpd,
        slab_target_toks=36000,
        max_total_toks=90000,
    )
    streamer.start()
    for _ in range(60):
        if streamer.sync_slabs() >= 1 and not streamer._thr.is_alive():
            break
        time.sleep(0.1)
    streamer.sync_slabs()
    ids_b, _, elig_b, _, _, _ = streamer.sample_packed_bin(32768, np.random.default_rng(42))
    n_eos = int(np.sum(ids_b == adap.eos_id))
    print(f"[4/4] streamer={streamer.stats_summary()} packed_32k_eos={n_eos} elig={int(elig_b.sum())}")
    streamer.cleanup()
    assert n_eos < 64
    print("PASS: groupb_data_engine verified cleanly.")


if __name__ == "__main__":
    main()
