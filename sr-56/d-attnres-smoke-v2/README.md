Builds-on: sr-56/d-attnres-1pass-abba@6a455975c

One-pass D512 stock/fused/fused/stock replay at 32K with fixed checkpointing. The private scorer import, CPU causality (max abs diff 0), two-update CPU replay (bitwise), and normal and injected-error eight-rank Gloo teardown were checked before launch. No H100 throughput or dev claims yet. The production D1024 trunk uses a different interface; do not apply this smoke's patch directly there.
