# Matched-context transfer (#08db3f1)

Both processes exited 0. Each model trained from scratch for 108 updates at T192. Short and long scoring used identical 1,274 target IDs, preceding IDs and 3,654 tokenizer-piece bytes from held-out training repositories. Lower BPB is better.

| Seed | Fit context | Test context | ID | Length-prior ID | Shuffled-prior ID |
|---:|---:|---:|---:|---:|---:|
|42|96|96|2.17318455|2.17269433|2.17350461|
|42|96|192|2.16987325|2.16941808|2.17030759|
|42|192|192|2.16996021|2.16914876|2.17010802|
|137|96|96|2.18422221|2.18512698|2.18796758|
|137|96|192|2.18274492|2.18367713|2.18654813|
|137|192|192|2.18274492|2.18375690|2.18677664|

Primary 96-fit / 192-test: length minus ID was -0.00045517 and +0.00093221 at 42/137. Length beat shuffled twice but did not beat ID twice. The ordering among methods was already the same at T96 test and remained the same with a T192 fit. Do not attribute the seed split to context transfer. Stop this screen without confirmation or GPU promotion; no official dev result.
