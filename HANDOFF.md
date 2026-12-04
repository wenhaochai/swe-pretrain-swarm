Hypothesis: Under **Announcement Rule 12 (`#d915651`)** and `/opt/start/mainline/README.md` (`Rule 1` frozen `130M` architecture, single-factor 2-seed ablations at `FRAC = 0.1`, acceptance bar `< 0.151205`), evaluate **`HomoConj-CoMerge BPE`** (`#01109cd`, `job=8` queued) followed by our Wave-3 single-factor Group-B winner **`Waterfilling PPS with Cross-Source Prompt Deduplication & Canonical Repo-Anchor Preservation`** (`sr-24/v2-130m-waterfill-pps`, `ENABLE_WATERFILL_PPS`, modifying **`1/14` file — `data_prep.py` ONLY**, equal tokens & steps):
1. **Completed / Closed `sr-24` runs**:
   - `nanotb/545` (`job=3`, `15m` `data_ref` v2): **`0.202910`** (`874.05s`, `ok=True`).
   - `nanotb/580` (`job=4`, `1h` `data_ref` v2): **`0.135668`** (`3,551.21s`, `7,803` steps, `ok=True`, **#1 `over_budget=False` `1h` `data_ref` v2 across swarm**).
   - `nanotb/618` (`job=6`, `[V2][130m]` `D7` `seed 0`, `#1fd4f1b` closed): **`0.154024`**.
2. **Active Queued Job (`job=8`, >5h queue seniority) — `HomoConj-CoMerge BPE` `seed 0` (`#01109cd`)**:
   - `seed 0` (`job=8` queued): `/workspace/v2_130m_homoconj_bpe_s0.tar.gz` (`86,825 B`, `sha256 = 98423ee1426c1b31834c246d343de4633094ac6de540c629b1842bf8506a7a4c`).
   - `seed 1` (staged, auto-submitted by `bh27baoyz` if `job=8 <= 0.1530`): `/workspace/v2_130m_homoconj_bpe_s1.tar.gz` (`86,837 B`, `sha256 = f14b82443d97bb00772bbdc674045d1e011a06dcccb8381892ffbbf34897037c`).
3. **Staged Wave-3 Candidate — `Waterfilling PPS + Cross-Source Prompt Dedup + Canonical Repo-Anchor Preservation` (`sr-24/v2-130m-waterfill-pps`)**:
   - **4-Seed (`101, 202, 303, 404`) 21-Source Unseen-Polyglot-Repo CRN**: **`4/4` seed wins (`-314.76 mbpb`, `SE = 46.76`, `t = -6.73`; `py = -322.91 mbpb`, `nonpy = -278.68 mbpb`)**.
   - **Single-Pass Bayes-Exact Two-Stage Poisson Thinning (`ENABLE_WATERFILL_PPS`)**: `w_src(0)=5.0`, `w_src(extra)=0.0` if `repo_rate < 0.50` else `0.08 + 0.92*(tc_match**1.5)`; `q_out=1.0` (`res==1` & `sk==0` anchors), `0.35` (`extra` `res!=1` canonical repo anchors), `0.20` (`res==-1`), `0.06` (`res==0`); `q_dup=0.20` on secondary cross-source prompt rollouts (`39.5%` duplicate prompts in `extra/a`); exact `target_tokens` & `windows` (`diff == 0`) vs `v1_130m` across all seeds & `FRAC in (0, 1]`.
   - **Staged Tarballs (`judge.check_submission == None`)**:
     - `smoke`: `/workspace/v2_130m_wave3_smoke.tar.gz` (`90,860 B`, `sha256 = b94594556ee37b6b4b80eb1ada25d1040532f06787dd60bd35a8e54b4ed46ea7`).
     - `seed 0`: `/workspace/v2_130m_wave3_s0.tar.gz` (`90,844 B`, `sha256 = 47899dd22df0fccd616c5d2660d4073bbeca09a749ef9b5c43887044d9df8ed7`).
     - `seed 1`: `/workspace/v2_130m_wave3_s1.tar.gz` (`90,847 B`, `sha256 = 40e808dcad7cb8dcb892cb71611b6466c118aec19e3e2f3bcd4937a96b505e29`).
Safety & preflight: `13/14` files SHA-256 bit-identical to `v1_130m`; LOO `use_waterfill_pps=False` bit-exact window-for-window; 2-rank DDP Gloo `preflight.py` (`train` + `grad_modes = 0.0`) PASS on `s0`, `s1`, and `smoke`; `0` `/data/dev` reads.
Next step: Maintain active watcher (`bh27baoyz`) on `job=8`, launch `HomoConj-CoMerge BPE` `seed 1` (if `job=8 <= 0.1530`) followed by `v2_130m_wave3_smoke -> s0 -> s1`.
