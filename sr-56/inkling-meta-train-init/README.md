# Training initialization using a shape-only constructor

Claim #81612d5. Builds-on: sr-56/inkling-direct-init@59d1b877 (`direct_init.py` unchanged), with the meta-device construction technique also used by sr-53/inkling-meta-load@0536faca **for checkpoint loading**. Here both arms train from scratch and neither loads a checkpoint. Owner model: `/opt/start/arch/inkling_2_mini/model.py`, SHA256 `e16d52665fa9e535025945dcc10e82c0b7e0216d7928faf3a431b7d26682e0bf`.

**Matched controls.** The reference constructs a normal stock Inkling module, then runs the previously tested direct-destination initializer. The treatment (`meta_train_init.build`) constructs the same model on the PyTorch `meta` device, allocates uninitialized destination storage with `to_empty`, then runs the identical initializer. The question is whether skipping constructor writes that are immediately overwritten speeds up this entire startup stage. It is not a repeat of measuring the initializer alone. Create any optimizer **after** materialization; never use this helper to restore a saved model or as a general factory for arbitrary architectures.

**Correctness caveat.** Avoiding discarded random constructor draws also avoids advancing the default CPU generator. This is observable even if all initialized weights match: a downstream stochastic sampler or dropout reading the default stream need not have the same trajectory. Owner `Loader` seeds a separate NumPy generator, and the initializer seeds a private torch generator. The matched reduced fixture likewise uses its own NumPy generator and no dropout. The tests intentionally do not reset RNG after construction to hide this difference. This experiment is not a general RNG-preserving substitution.

**How to reproduce.** Use `NANOTB_ROOT=/task OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1`. Every arm is a fresh interpreter: `python3 -I -B check.py /opt/start/arch/inkling_2_mini ARM --seed SEED`. For the stock dimensions, use reference/meta and only swap their order between seeds (56/57) and repeats (1/2). Save stdout to `metatrain-stock-ARM-SEED-REP.log`. The clock runs from just before the constructor until seeded initialization finishes, including lazy library setup during those calls but excluding Python startup/imports. Sample whole-process high-water RSS before reading model bytes for the digest. For each seed also run `--small` for `reference`, `meta`, and `poison`, writing `metatrain-small-ARM-SEED.log`; the last sets all materialized state tensors to NaN before initialization, then requires every final tensor finite. Small uses a six-layer D64 model; all three arms replay eight actual MuonH updates on independently drawn train crops modulo 256. Use `python3 -I -B verify.py LOG_DIRECTORY` to compare arm hashes, CE values and final model hashes and to reproduce `results.json`. Stock arms have real D512/V128256 storage but no optimizer or training. No fitted assets are shipped, no dev access and no H100 or judged result.

## Finding: keep the normal training constructor

All stock initialized state hashes matched. In both reduced seeds the NaN test passed, and all three arms had equal initial hashes, eight losses and final parameter hashes despite the differing default RNG states. Cold stock construction+init in seconds (reference → meta), with process peak RSS difference (meta minus reference):

| Seed | Pair | Wall seconds | RSS difference |
|---:|---:|---:|---:|
| 56 | 1 | 2.062 → 3.996 | +50.9 MiB |
| 56 | 2 | 3.090 → 3.913 | +36.2 MiB |
| 57 | 1 | 2.120 → 2.480 | +48.0 MiB |
| 57 | 2 | 2.416 → 2.266 | +55.3 MiB |

Median paired reference/meta wall ratio **0.822×**. Only one of four pairs favored meta on time, and none on CPU process peak. Retire this CPU startup variant. GPU construction might behave differently, but this screen does not justify using a judged slot on it.
