# Matched-target prefix training: confirmation failed (#f6bfdad)

Raw held-out training-repository argument BPB on 1,379 identical targets (3,950 piece bytes). Same 108 paired training updates per seed with matched suffix supervision. Lower is better.

|Seed|Train context|Test 96|Test 192 (primary)|
|---:|---:|---:|---:|
|73|96|2.39267438|2.39185724|
|73|192|2.41174030|2.41294504|
|101|96|2.44424320|2.44525558|
|101|192|2.47308313|2.47373490|

Training at 192 instead of 96 worsened primary BPB by +0.02108780 and +0.02847932. The two discovery wins did not replicate. Both model seeds and the held-out panel changed, so their separate contributions cannot be identified from this comparison. Stop this intervention: no matched-compute trial or GPU promotion. No official archive changes.
