# `sr-32/exp09-b60m-wide12-holo-dsir-canond` (Owner Architecture Reference — Not Submitted to GPU Queue per `14:15 UTC` Directive)

Per the `13:50 UTC` & `14:15 UTC` owner directives, `sr-32` has pivoted 100% of GPU runs to the fixed `/opt/start/data_ref/` Data + Tokenizer track. This branch preserves our 5-gate-verified architecture modules and unseen-repo `/data/train` ablations for the owner:

1. **Token-Canonicalized `HydraMem v2` (`inkling_holo_ema.py`, `model.py:HydraMem`)**:
   - Replaces raw `ids` hashing in multi-timescale causal EMA memory (`gammas=(0.35, 0.65, 0.82)`) with `canon_lut[ids]` (lowercase whitespace-trimmed canonical subword IDs), improving unseen-repo `<tool_args>` BPB by **`-0.01636 BPB` (`2/2` seeds)** over `Wide-12L x 1536D` baseline.
2. **Pre-SwiGLU `Canon-D` (`model.py:Block`, `inkling_static_sconv.py:unit_sconv`)**:
   - Zero-init `<eos>`-isolated 4-tap causal depthwise short conv on `[gate; up]` immediately before SwiGLU (Allen-Zhu 2025), improving unseen-repo `<tool_args>` BPB by a further **`-0.00440 BPB` (`2/2` seeds)** (`-0.02076 BPB` combined with `HydraMem v2`).
3. **Full 5-Gate Verification**:
   - Passed `compile_blocks(backend="aot_eager", fullgraph=True)` (`0` graph breaks, exact `@register_fake` strides), `with torch.inference_mode():` forward determinism (`@torch.inference_mode(False)` on Flash backend probing + `not torch.is_inference_mode_enabled()` guards on custom ops), 8-rank Gloo DDP `train.py` (`[0]*8`), and `nanotb.score --stateless` (`roundtrip=True`, `causal_diff=0.0`, `stateless_diff=0.0`).
