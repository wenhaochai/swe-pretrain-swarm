# Short-to-long gap calibration: one win, one tie (#f850976)

Both seeds completed 108 updates at T192 and exited 0. Calibration used 1,340 targets on 24 training repositories; test used the same 1,274 targets / 3,654 piece bytes across input lengths on 24 separate training repositories. BPB below is train-only, not official dev.

|Seed|Test context|Fit context|Raw|Global|Two-bin|
|---:|---:|---:|---:|---:|---:|
|42|96|96|2.20552732|2.17954590|2.17954590|
|42|192|96|2.20244934|2.17625424|2.17625424|
|42|192|192|2.20244934|2.17625424|2.17625424|
|137|96|96|2.23224985|2.19136033|2.19001591|
|137|192|96|2.23154579|2.18980798|2.18829790|
|137|192|192|2.23154579|2.18980798|2.18854301|

Primary (96-fit at 192) tied global for seed 42, where both bins selected 0.90. Seed 137 selected 0.85/0.90 and beat global by 0.00151009 BPB. With the short-fit threshold, 21/1274 and 45/1274 targets changed bin as a result of additional context. Strict wins on both seeds were required: no transfer follow-up or GPU promotion. The tie arose before transfer; it is not evidence of context breaking a previously nonconstant fit. No official recipe changes.
