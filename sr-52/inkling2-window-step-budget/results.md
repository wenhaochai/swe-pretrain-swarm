# The modeled update allowance did not give a consistent win

| Seed | Stock 108 | Short 108 | Stock 130 | Short 130 | Short 130 − stock 108 | Short 130 − stock 130 | Interaction |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 83 | 2.47514449 | 2.43293413 | 2.43913737 | 2.41871506 | -0.05642943 | -0.02042231 | +0.02178805 |
| 149 | 2.38232374 | 2.39646535 | 2.41230868 | 2.39726378 | +0.01494004 | -0.01504491 | -0.02918652 |

Lower held-out TRAIN argument BPB is better. Interaction = (short − stock at 130) − (short − stock at 108). Contrasts use worker precision. The 108-step cells come from `1effd88c`, not new fits. Each new fit scored the same 1,411 targets/4,020 bytes. Compact-extent parity checks passed. The schedule spans its respective update budget; the two endpoints are not checkpoints on a single training trajectory.

The primary short130 vs stock108 comparison won 1/2, short of the required 2/2. At matched 130 updates short beat stock twice, but at seed 149 both 130-update fits were worse than their respective 108-update fits. Do not infer a reliable benefit from extra updates or a cause for the official matched-wall gain. No production change.
