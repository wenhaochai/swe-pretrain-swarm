# Rejected: keeping query-gradient partials local to a CTA

Separate from the unpacked input pointers in the parent directory. Stock updates the same FP32 dQ partial on each row tile; with four tiles/program the stock kernel stores it four times and reads it three times. A register-held accumulator can use a single store instead without additional state passes. Implemented both full-width pass B and a tuple of sixteen 64-column accumulator slices. Both matched every interpreted output and VJP on N137 D1024 arbitrary upstream grads (one and three queries).

**Do not stage at D1024.** In the aligned 4-state 3-query SM90 compile, stock took 96 registers/thread without spills. Both local variants hit 255 registers and spilled. Full-width (4 warps) had 956/944 bytes of ptxas-reported spill stores/loads, still 184/92 at 8 warps. The narrow-slice variant had 1,576/1,256 bytes. The gain is only 72 MiB out of the modeled stock logical accesses per S2 call/rank at four tiles/program (3.95%). This does not prove an H100 slowdown; it is a resource-based decision not to spend a slot.

Run `python3 -IB compile.py`, `python3 -IB compile.py controls`, `python3 -IB check.py`, and `python3 -IB cost.py`. Text outputs included; no binaries, fitted data or caches.
