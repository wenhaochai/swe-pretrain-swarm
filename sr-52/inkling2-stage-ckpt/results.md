# Stage-dependent checkpoint audit (#3afae5f)

Three consecutive synthetic SGD updates on the actual reference and candidate model paths at 24 layers, D32. Test threshold 96 local tokens (production threshold 32768). Both models saw identical batches and initialization; CPU only.

| Local shape (batch × length) | Reference checkpoint calls | Candidate calls | Loss (both) |
|---|---:|---:|---:|
|2 × 48|36|24|6.0639505|
|1 × 96|36|24|6.2544017|
|2 × 96|36|36|6.1193209|

Logits, loss, gradient presence, gradient values and post-update parameters matched with zero tolerance after every update. Exit code 0. The switch follows total token count, not sequence length alone. This does not measure GPU step time, peak memory, or argument BPB. A peak-token-only preflight would bypass the partial policy; any H100 test should check both lower-token shapes as well as the peak shape with optimizer and loss workspaces. No change to official job 1.
