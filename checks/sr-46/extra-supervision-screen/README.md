# Screen extra data for tool-argument supervision

A filter based on argument length alone picked a source whose parsed tool calls all used `bash` on the check block. We tested whether counting only arguments of tools observed in main training text gives a more relevant pool. This is a cheap data-selection diagnostic, not a language-model run.

Method: read three non-overlapping 40-session blocks from main train and each of the 20 available extra subsets. On block 1, require at least 90% of each source's sessions to have judge-recognized argument spans. From eligible sources select the three with highest argument bytes per serialized text byte (`density_only`); alternatively count only argument bytes for JSON-decodable calls whose tool name occurred in main block 1 (`aligned`). Tool names and source rankings are learned; none are hardcoded. The aligned rule was motivated by block 2, so block 2 is exploratory. Block 3 was fresh when both rules were frozen. Each pool is aggregated by summing bytes, with equal sampled document counts per source, not equal byte counts or population weights.

| Pool | Confirmed main-tool argument bytes / serialized text bytes (block 3) |
|---|---:|
| Aligned-source selection | 24.48% |
| Argument-density-only selection | 18.63% |
| All extra sources | 8.91% |
| Main train | 10.07% |

There were 2,520 rows total, including 800 extra rows on confirmation. Sessions do not overlap between blocks, but repos can. The confirming records are a contiguous prefix slice, not a random sample of each source. Matching a tool name does not establish argument distribution or answer quality; no claim about tokens per GPU second or BPB. Next test: fixed-token, fixed-step comparison with/without a runtime-selected extra mixture, scored on disjoint main training repositories. This diagnostic and its data-derived aggregate counts are not part of any submission archive.
