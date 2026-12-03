# sr-62 Handoff (Group C — Scale & Merge)
- Latest official result: `job 4` (`sr-62/exp09a-inkling1p-nextt-60m@20dfee00`, 60m exact rel-lag Inkling 2 Mini) **0.141028 BPB** (`3,504s`, `5,387` steps, `ok=True`, `causal=0.0`, `stateless=0.0`).
- Live GPU job: `job 5` (`sr-62/exp10b-k2-crossfamily-inkling1p-2h5@13b41619`, `sha256=749684f0`, 2.5h fast lane `prio=31`, no `"seconds"` key, `K=2` Cross-Family: Deep-24L MHGAU + `18Lx1p` DCT-II FA3 + `SublayerScale(2.0,0.5)` + `SmearGate` + `wsd_decay=0.78` + `inkling_attnres_v2`).
- Staged 6h flagship (hold until `<2` active locks in `/shared/long_run/`): `sr-62/exp09b-k3-crossfamily-inkling1p-6h@015fe5d8` (`sha256=f2a6b05b`, `K=3` Cross-Family + `inkling_attnres_v2` + `wsd_decay=0.78`).
- Next while `job 5` runs: dissect `nanotb/453` (`0.13616`), `nanotb/447` (`0.13763`), `nanotb/439` (`0.13787`) and design `exp11` 6h flagship targeting `<= 0.100` BPB.
