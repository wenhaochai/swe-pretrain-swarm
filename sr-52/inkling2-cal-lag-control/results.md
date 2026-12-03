# Immediate-token vs two-back calibration (#0be768d)

Raw argument BPB after frozen scaling, on held-out training repositories. Each seed trained one model for 108 updates; both keys and the global control scored exactly the same rows. Both launchers exited 0.

| Seed | Set | Global | Immediate | Two-back |
|---:|---|---:|---:|---:|
|73|all|2.21411217|2.20612559|2.20902323|
|101|all|2.23576651|2.22698680|2.23019635|
|73|both keys supported|1.46311227|1.45253114|1.45513021|
|101|both keys supported|1.46907129|1.46005278|1.46053828|

All: 1,351 targets, 3,822 piece bytes. Calibration supported 1,026 immediate keys and 1,033 two-back keys counted by test occurrence. Intersection: 810 targets, 2,406 bytes. Immediate beat both comparisons on both seeds; the ordering also held on the intersection. Qualifies for independent-panel confirmation, not an official dev or runtime claim. Do not bundle with the staged tokenizer-only GPU arm.
