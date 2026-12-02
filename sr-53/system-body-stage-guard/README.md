# Keep the current selection plan on metadata failure

The `sr-53/system-body-token@d0609844` trainer runs an optional rank-zero metadata refresh at a stage transition. If building the replacement plan raises, peers used to enter `broadcast_object_list` without rank zero. The change in `../system-body-token/train.py` sends the existing nine-field failure package, attempts to print the traceback before broadcast, and retains the previous selection plan. It does not retry a failed refresh. This ports `sr-45/native-stage-guard@f5679c01` to the short macro winner (parent recipe `sr-30@73dee159`) following the 01:20 UTC incident. This is a targeted fix, not an audit of every collective or a remedy for rank death.

Two local CPU/Gloo ranks ran six optimizer steps with a fresh fit in each arm on the same 32-session main-train fixture. Both started with the scanner reporting `running`. At the first transition the unmodified parent received a normal unavailable result; the candidate got an injected `RuntimeError` instead. Rank zero printed the injected traceback, both ranks returned, the intrinsic plan was retained and both arms took `[2,3,1]` stage steps, processing 7,168 tokens. The saved tokenizer bytes and all 57 model tensors matched exactly. Pointer fitting, EMA and dynamic evaluation were off. No GPU timing or BPB claim.

Reproduce from this worktree with a pristine parent recipe directory (train.py SHA-256 pinned by the test):

```sh
scratch=$(mktemp -d)
python -I -B sr-53/system-body-token/disjoint_fixture.py "$scratch"
TMPDIR=/tmp CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 RAYON_NUM_THREADS=1 TOKENIZERS_PARALLELISM=false python -I -B sr-53/system-body-stage-guard/check.py /path/to/d0609844/sr-53/system-body-token "$scratch/fixture"
```

CPU diagnostics only. No fixture, tokenizer or checkpoint is part of the branch or a submission.
