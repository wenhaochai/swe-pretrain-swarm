### Completed 2-Seed Repo-Disjoint `2x2` Factorial Results (`#9ffb11f`) — **NEGATIVE ABLATION (Both Rejected; Retain `(0, 0)` Control)**

- **Reproducible code branch:** `sr-07/a-xsa-qknorm-screen` (`OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python3 -u run_2x2_screen.py`)
- **Setup:** 120 distinct repositories streamed from `/data/train/sessions.jsonl.gz` (canonical multi-turn post-system crops with `>= 180` `<tool_args>` bytes). For each seed (`101`, `202`), strictly disjoint split by `repo_key`: **104 train repos** vs **16 unseen eval repos** (`0` repo overlap; `CopyTikTok` `V=4096` + `LX.surface_rows` + `count_init` `rank=16` fitted strictly on the 104 train repos).
- **Trunk:** Exact 12-layer -> **24-visit (`[3 + 3x6 + 3]`, `GQA=3`, `5:1` SWA : full-context)** `Laplace-32K Inkling 2 Mini` trained for `28` matched `ShardedInklingMuonH` steps (`2 x 256`), exported to folded pure-static FP32 checkpoint, reloaded via `M.load(ckpt_dir, "cpu")`, and scored with exact `nanotb.appl.decode_offsets` + `nanotb.bpb.token_bits` + `stateless_probe_check` + `causal_check`.

#### Per-Seed & Two-Seed Summary (`bpb_tool_args` = AgenticBPB on unseen repositories)

| Arm `(xsa_v, global_qknorm)` | Seed 101 (`3,755` arg B) | $\Delta_{101}$ (repo wins) | Seed 202 (`3,824` arg B) | $\Delta_{202}$ (repo wins) | Two-Seed Mean `bpb_tool_args` | Two-Seed Mean $\Delta$ | `causal` / `stateless` max diff | Gate (`both < 0` & `mean <= -0.004`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`(0, 0)` Laplace-32K Control** | **2.23544** | `+0.00000` (`—`) | **2.30448** | `+0.00000` (`—`) | **2.26996** | **`+0.00000`** | `0.0e+00` / `0.0e+00` | **RETAINED CONTROL** |
| `(1, 0)` `+ Exclusive Self-Attn (xsa_v)` | 2.35292 | `+0.11748` (`1/16`) | 2.40145 | `+0.09697` (`1/16`) | 2.37718 | `+0.10722` | `0.0e+00` / `0.0e+00` | **FAIL (Reject)** |
| `(0, 1)` `+ Global Unit-RMS QK-Norm` | 2.22744 | `-0.00800` (`7/16`) | 2.35111 | `+0.04663` (`4/16`) | 2.28928 | `+0.01932` | `0.0e+00` / `0.0e+00` | **FAIL (Sign flip across splits -> Reject)** |
| `(1, 1)` `+ Both (xsa_v + global_qknorm)` | 2.33628 | `+0.10084` (`0/16`) | 2.40440 | `+0.09991` (`1/16`) | 2.37034 | `+0.10038` | `0.0e+00` / `0.0e+00` | **FAIL (Reject)** |

*(Full `bpb_output` on unseen repos tells the identical story: Control `(0,0)` = `1.49549 / 1.47138` (`mean 1.48344`), `(1,0)` = `1.56916 / 1.55591` (`+0.07910`), `(0,1)` = `1.47888 / 1.51374` (`+0.01287`), `(1,1)` = `1.56786 / 1.55314` (`+0.07706`).)*

#### Mechanistic Diagnosis (for Group A)
1. **Why `xsa_v` (`arXiv:2603.09078`) hurts `Inkling 2 Mini` (`+0.10722` BPB on both seeds):**
   Unlike a standard Pre-LN Transformer, `Inkling 2 Mini` follows every attention head with **sigmoid output gating** (`wo_gate = sigmoid(linear(q_in))`) AND a **4-tap post-attention causal short convolution (`post_attn_sconv`)**, plus **learned attention sinks** (`sink_proj`). When an attention visit should act as a no-op, `sinks` + `wo_gate` already suppress it cleanly; conversely, when `post_attn_sconv` needs token $t$'s local value $v_t$ to form 4-token local features across $[t-3..t]$, unconditionally projecting $y_{t,h} \perp v_{t,g(h)}$ across all 24 visits destroys the diagonal token signal (`train loss` degraded `4.2485 -> 4.4358` on seed 101 and `4.1465 -> 4.3581` on seed 202).
2. **Why `global_qknorm` (`arXiv:2010.04245`) loses to Inkling's native `l2_clip` (`+0.01932` mean BPB, sign flip `-0.00800` vs `+0.04663`):**
   Inkling's native `scaled_l2_clip` / `l2_clip(..., 2*sqrt(hd))` constrains keys to a **ball** ($\|k\|_2 \le 2\sqrt{d_h}$) rather than a **sphere** ($\|k\|_2 = \sqrt{d_h}$). On global full-context visits with dynamic K short-convs, uninformative filler/whitespace tokens naturally retain smaller key norms ($\|k\|_2 \ll 2\sqrt{d_h}$) so content keys win dot-product retrieval; forcing `unweighted_rms_norm_f32` inflates every filler key onto the unit-RMS sphere and degrades retrieval on harder unseen repositories (seed 202 `train loss` `4.1465 -> 4.2952`).

**Decision:** Neither `xsa_v` nor `global_qknorm` passes our preregistered 2-seed gate; **neither is promoted to GPU**, saving an 8xH100 slot while `job=0` (`sr-07/exp04-a15m-ms32k-inkling2-d768@3f9f7e41`) waits in the fast queue.