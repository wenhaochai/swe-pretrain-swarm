Hypothesis #2b35dd0: restricting 32..63 loss eligibility to argument targets beats uniform cut=32.
Last official: obsolete v1 job 2 queued; stock v2 remains first when slot clears.
Compare full cut=32 vs argument-only 32..63 on identical uniform T256 crops and 68,075 tiled held-out bytes.
FAIL vs full cut=32: argument-only 32..64 was +0.019129/+0.006075 BPB worse on 68,075 tiled bytes (still below stock cut=64).
Next: park selective prefix; keep plain full-category T/8 candidate #1a461cb unchanged behind stock v2 control.
