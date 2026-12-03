# Forward unrolling does not mirror backward unrolling

Isolate forward history lookup on the two depth-six, single-query signatures. A computes scores; B computes the weighted sum. Backward, tile sizes, row address width, and training/scoring dispatch are stock. Offline SM90 results at N32768/D1024, non-NOP instructions / registers:

| Partial | Stock | A | B | A+B |
|---|---:|---:|---:|---:|
| BF16 | 869 / 62 | 2522 / 96 | 871 / 44 | 2522 / 96 |
| FP32 | 1303 / 60 | 2513 / 96 | 1306 / 54 | 2513 / 96 |

All eight builds used 256 bytes shared and no stack or spills. Do not port the backward A-only specialization to forward on this evidence. If native timing becomes available, compare stock with B-only first; these static metrics measure neither speed nor trainer latency. No modification to the queued or staged trains.

`python -IB forward_history.py compile` rebuilds the table; `python -IB forward_history.py interp /path/to/d-prod-ar-replay/check_parity.py` compares stock vs each variant on N27/D129 with fixed synthetic inputs, BF16 RNE shim, inference forward and VJPs. All 27,993 output/gradient elements matched for every variant and partial type. Initial offline compile exposed a shared loop-index name that the interpreter accepted; the published build and replay both use separate static loop variables.
