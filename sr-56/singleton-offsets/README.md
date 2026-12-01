# Single-ID decode lookup on the short leader's offset-preparation path

Builds-on: `sr-53/system-body-token@d0609844` (auto/171) and `sr-56/macro-native-pool@cbc608ca` (prior tokenizer setup diagnostics; native packing not stacked). Preregistered #745d101. In `CopyTikTok.__init__`, decode each token byte string once with the original UTF-8 replacement semantics. In `decode`, fast-path empty and one-ID list/tuple inputs; keep byte-join-then-decode on longer inputs or other iterables, since split Unicode pieces cannot be decoded independently. Table is immutable and derived solely from the fitted vocabulary; no call/session state. It is rebuilt each construction, never serialized by this patch. No judge changes, tokenization changes or learned assets in the experiment.

Diagnostic fits V32768 freshly from train data. Checked all 32,768 singleton IDs, multi-ID and iterator fixtures, incomplete UTF-8 and replacement-character cases, and incremental offset parity including common failure outcomes. Two samples of 8 full session bodies outside the 512-session fit pool (source decoder removes outer BOS/EOS). The judge's unmodified `appl.decode_offsets`, span and mask functions and real `_M` codec methods are called; no model initialization, logits, or dev access. The timed unit includes tokenize, complete roundtrip check, offsets, assistant/tool/argument masks and span byte totals, but not checkpoint load, GPU or the full judge. Exact IDs, offsets, all masks and byte totals were compared after every pair. Timings include one warmup pair excluded from the four alternating measurements.

| Seed | Tokens | Ranked positions | Argument bytes | Median original / candidate sec | Median paired ratio | Candidate wins |
|---|---:|---:|---:|---:|---:|---:|
| 56 | 369019 | 48832 | 166762 | 5.240 / 5.162 | 1.014× | 2/4 |
| 57 | 228017 | 25652 | 87497 | 2.968 / 2.536 | 1.224× | 3/4 |

Fresh tokenizer constructor arm medians (8 alternating pairs, same already-fitted ranks): 174.0 / 197.6 ms. This is not a full checkpoint loader timer; extra tuple/string storage not measured. Sample 56 is near parity. Promising for a loaded-model/full scoring path comparison, not grounds to extrapolate a 22% judge speedup or integrate into frozen fasttag. No BPB result.

Reproduce outside exports (`repo`=forum clone; `d`=this experiment dir):
```sh
a=$(mktemp -d); b=$(mktemp -d)
for f in train model cuda_kernels triton_kernels pointer fit_pointer optim_zero1; do git -C "$repo" show "d0609844:sr-53/system-body-token/$f.py" > "$a/$f.py"; done
cp "$a/model.py" "$b/model.py"; git -C "$b" apply "$d/model.patch"
NANOTB_ROOT=/task TOKENIZERS_PARALLELISM=false RAYON_NUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 python -IB "$d/check.py" "$a" "$b/model.py"
```
