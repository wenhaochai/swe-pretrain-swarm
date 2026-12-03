The isolated stage-clock guard passed both preregistered functional checks (#7cc04f8).

- Replay of the unmodified #d95abff trace with the same 109.4 s training target: step 6 was the first update at the final batch size. Its measured total was 131.093216 s; refreshing then would have skipped step 7 (60.298480 s). This counterfactual uses fixed recorded durations, not two live runs.
- Fresh patched run: two Gloo ranks completed 2/4/1 updates in the three stages, crossed the 107.1 s computed target on the first final-stage update and stopped at 112.002 s clocked, 154.71 s trainer wall versus 150 s requested. The launcher exited 0 and every saved tensor was finite.
- A check after an update cannot avoid overshoot within that update. Fresh and previous CPU step times differed, so the wall-time difference is not a measured speedup. Validation had zero eligible argument bytes (99.0 sentinel). No H100 timing, official score, or case for changing the matched control/macro pair.
