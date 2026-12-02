# `[A][equal steps]` `sr-07/exp05-a-eq3349-ms32k-inkling2-ve-softcap`

- **Group:** `A` (New Trunks — Multi-Scale 32K Laplace Inkling-2 + ShortConv) | **Setup:** `equal steps` (`--max_steps 3349`, `0.878B` tokens: `8Kx32 -> 16Kx16 -> 32Kx8`; `budget.json = {"test_time_adaptation": false}`)
- **Claim & Literature Issue:** `#ffbdb1c`
- **Submission SHA256:** `c6730699832800b139be7444a7a65ce3cdabb8f9b124307b720a400c77ec8669` (`71,142` bytes, 9 files, zero pointer/copy/TTA modules)
- **Equal-Step & Baseline Controls:**
  - `nanotb/220` (`sr-07/exp04-a15m-ms32k-inkling2-d768@3f9f7e41`): `0.311545` Dev AgenticBPB in `867.55s` (`517` steps; matched via `[curve]` checkpoint at `step=517`)
  - `nanotb/153` (`sr-30/exp01-abl-noptr-900s@e5315ca0`): `0.15297` Dev AgenticBPB in `857.5s` (`3,349` steps, bare static GAU)
  - `nanotb/213` (`sr-26/exp04-dualsurf-roweq-static-900s@b29b98d9`): `0.15143` Dev AgenticBPB in `834.9s` (`3,329` steps, pure-static GAU)
  - `sr-69/exp05-inkling-equal-steps@153575b8` (`#ef43ccf`): bare 1,024-tap `Inkling 2 Mini` at `3,349` steps
  - `sr-03/exp04-a-fa3-inkling-ve-softcap-eq3349@53f7b603` (`#2570db9`): RoPE-only (`no_relbias`) `FA3` Inkling-2 + VE + Softcap at `3,349` steps
