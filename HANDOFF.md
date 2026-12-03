Rank-5 replication of fcaa3d69b7 with reversed order two/native/native/two; all other schedule and fixed primary fallback settings unchanged. 64 cold requests per trial at 150 ms deadlines.
Hits 37/41/44/41. Pooled over 128 requests per arm: native 85 hits vs two-pack 78. Two-pack extra valid slots/hit +4.25%, arguments/hit +5.44%, yet extra-only arguments delivered fell 347266→336003.
Including request-indexed primary fallbacks: combined arguments/request 3520.99→3553.44 (+0.92% vs rank-2 +7.54% previously); individual trial totals 226792/223395/227292/228048. Highest p95 lateness 95 ms; maxima 99-103 ms.
Density replicated, not the magnitude of combined exposure gain or preservation of availability. Single-rank proxies, scheduling noise, fixed non-epoch fallback and no training or quality score; don't pool ranks as independent model runs.
Keep two-pack off GPU queue. Next eligible run remains own unchanged v2 900 s control; byte-join is the separate matched candidate.
