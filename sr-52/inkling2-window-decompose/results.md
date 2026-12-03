# Short sliding range passes the matched-update screen

All six scratch fits ran 108 updates and scored the same 1,351 argument targets (3,822 bytes) from held-out training repositories. Only sliding layers changed. Both workers passed compact-extent output and gradient parity checks.

| Seed | W24/E24 | W24/E12 | W12/E12 | Range delta at E12 |
|---:|---:|---:|---:|---:|
| 42 | 2.23763642 | 2.23967971 | 2.21803471 | -0.02164500 |
| 137 | 2.27419242 | 2.27315780 | 2.27172244 | -0.00143536 |

W is the sliding window and E is the extent of relative bias. Halving E alone split against stock. At fixed E12, halving W improved BPB at both seeds, with a much smaller effect at 137. W12/E12 beat both controls twice (4/4). This is equal-update CPU evidence at T96, not a speed measurement or a test of the official 512/1024 windows. Replicate on another repository panel before selecting a production change.
