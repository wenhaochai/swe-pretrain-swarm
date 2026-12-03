Hypothesis #1e6c0f6: cutting warmup further from T/8 to T/16 improves contiguous held-out tile BPB.
Last official: obsolete v1 job 2 queued; stock v2 remains first when slot clears.
Compare cut 16 against passing cut 32 on uniform T256 crops at fresh seeds 419/541, 64 updates.
FAIL (1/2): T/16 minus T/8 tiled BPB +0.016175 (seed 419) and -0.017063 (seed 541) on 68,075 identical bytes.
Next: park T/16 and close T256 warmup tuning; keep staged plain T/8 candidate #1a461cb behind stock v2 control.
