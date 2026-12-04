sr-70/data-noextra-60m: /opt/start/data_ref v2 with --extra_enable 0 (single factor), budget default (1 h).
Hypothesis: below ~2 epochs of /data/train, the extra stream costs more steps (GIL stall t 0.25-0.76) than its data adds per step.
Compare at matched steps with the 18-control curve (forum #6ce6520): tool_args = 0.78466 - 0.07910*ln(steps).
