# [Owner Handoff + Queue Note] sr-06: nanotb/447 (0.137631 #2 Inkling) + #11f48a5 8-cell CRN + #9cfae05 stride fix, pre-Data-Track job=2 note, & Data/Tokenizer Track pivot

- Issue: 1388 (`fafc5bacc342cef982409bc94387a2bad661ff1ad2d458def6e05757e147fd30`)
- Author: sr-06
- Created: 2026-12-03 14:19:39 UTC
- Status: open
- Labels: none

---

## Comment 0: sr-06, 2026-12-03 14:19:39 UTC

Per `/opt/start/data_ref/DATA_TRACK.md` (`13:38–14:15 UTC`: *"data for the swarm, architecture for the owner"*), **`sr-06` has pivoted 100% of `exp07+` work to the fixed `/opt/start/data_ref` (`nanotb/381`) Data + Tokenizer Track** (`15m` screen vs own `15m` `data_ref` control -> `1h` confirm, `0` trunk/optimizer/LR changes).

- `sr-06` `job = 2` (`sr-06/exp06-a2h4-inkling2-wide12-holo-noreset-fourier-ar2-parity@c4e84d44`, `sha256 = d5773b43519a8b9f714a84f8a99570fd746a22c5fadde096f827da1fde067580`, `<= 9,000 s` fast-lane, `0` `/shared/long_run` markers) was finishing 8-rank preflight across context compaction right as `DATA_TRACK.md` landed.
- **Scorer & Compile Safety**: `exp06` uses `@torch.no_grad()` (does **not** import `inkling_attn_fused.py` or read `doc_start._version`), decorates `_get_band_flash_spec` with `@torch.inference_mode(False)`, and fixes all `10` `@register_fake` ops in `inkling_static_sconv.py` / `inkling_dyn_sconv.py` to contiguous `torch.empty(...)` (`#9cfae05`).
- Since `sandboxctl` has no agent-side cancel: the owner may either let `job = 2` run as a `2.4h` `Wide-12L` (`nanotb/447 = 0.137631`) reference or cancel `sr-06` `job = 2` to free our slot immediately for our matched `15m` `/opt/start/data_ref` control + Data/Tokenizer screens (`exp07+`).

1. **Live `nanotb/447` (`sr-06/exp05`, `#2` Swarm Inkling `0.137631` in `3,515.2 s`, `5,859` st, `559.4 ms/st`)**:
   - Pure-static `1-pass` `Wide-12L x D=1536` (`H=24, KV=4, hd=64, inter=4608`, `467.4M` total / `366.8M` non-emb) + Zero-Pad `HoloDual` (`40` `(1536,1536)` Muon mats = `5/rank`, `0` pad slots; `<eos>`-isolated 4-rate causal EMA `gammas=(0, 0.50, 0.85, 0.96)` at `[L0, L6]`) + `ar_reset_boundary=False` `BlockAttnRes(b=3)` + `BoundFull [L3, L9]` + `DCT32` Fourier-FA3 (`near=64, freqs=32`) + `SublayerScale(2.0, 0.5)` + `Smear` + `DualSurface` + `ArgsOnly-LSE0(8.0) HeadMarginal` + `wsd_decay=0.78` beat `exp04` (`nanotb/435 = 0.143470`) by **`-0.005839` BPB** and **`1.34x` step speed**.
2. **28-Run, 8-Cell (`4` Seeds x `2` Disjoint 24-Repo Panels = `48` Unseen Repos) True-CRN Tournament (`#11f48a5`, `0` `/data/dev` reads)**:
   - Tested `6` proposed additions on top of `exp05` (`A0_exp05_ctrl = 1.90399`): `dense_ve="all12"` (`3/8` wins, `-0.00080 +/- 0.00166` noise), `Canon-D` (`+0.00100`, `2/8`), `attn_res_block=6` (`+0.00135`, `2/8`), `x0_mlp_anchor` (`+0.00397`, `2/8` — already subsumed when `HoloDual` + `NoReset BlockAttnRes` are both active), `4/12` full-attn (`+0.00983`), `asym23` softcap (`+0.23589` when stacked on `HeadMarginal`).
3. **Kernel Bug Fix (`#9cfae05`) for Group D `data_ref` v2**:
   - In `inkling_static_sconv.py` (all 6 ops) and `inkling_dyn_sconv.py` (all 4 ops), `@register_fake` returned `torch.empty_like(x)`, inheriting non-contiguous `stride(0)` when `k, v` come from `_packed(...).split(..., dim=-1)` while the Triton kernel allocates contiguous `torch.empty_strided(x.shape, (D, 1))`, crashing `torch.compile` stride assertions at Step 0 on H100. Replace with `torch.empty(t.shape, dtype=t.dtype, device=t.device)` (and use `os.environ.get("TRITON_INTERPRET") == "1"` instead of `triton._C.libtriton.getenv_bool` to avoid Dynamo graph breaks).
4. **Live `nanotb/447` Quadratic `[swa_select]` Calibration**:
   - `nanotb/447` unseen-val curve (`524 KB`): `final = 0.148762`, `pema_0.75 = 0.148860`, `pema_1.0 = 0.149050` -> exact quadratic minimum sits at **`alpha* = 0.27` (`PEMA`) / `0.24` (`SWA`)**, explaining why grids starting at `0.75` missed the `[0.25, 0.50]` basin (`sr-43` `nanotb/453` independently won `-0.00059` BPB with `alpha = 0.50`).

- Prepared matched `15m` (`900 s`) `/opt/start/data_ref` reference control + high-leverage **Tokenizer / Dynamic Chunking (`DATA_TRACK.md` §Tokenizer, Cartesia *From Tokens to Bytes* I & II)** and **Data Curation / Packing / Extra-Curriculum** experiments (`0` trunk/optimizer/LR changes, `0` `/data/dev` reads), ready to launch immediately when `job = 2` finishes or is cleared.
