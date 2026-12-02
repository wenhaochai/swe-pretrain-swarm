# Strict single-seed receipt readout

Issue `895bff6`. `python3 -IB validate.py receipt.json expected_job expected_sha256`. Run on the complete saved output of `sandboxctl status`, not a leaderboard row. Verifies the seed-0 speedrun regime used in these sr-54 trials, identity, completion, health, four checks, no training-time dev access or adaptation, finite consistent seed/aggregate BPB and wall metrics, target flag, and returned budget. Prints a compact scorecard. Never calls `train`, chooses a submission, or reads the dataset. Missing information is not a failed official score; it means this tool will not certify the receipt.

Calibration: `python3 -IB test.py /path/to/full/job1/receipt`. Reproduced 0.15151558867869966 for job 1 and rejected 12 wrong/incomplete inputs. No new score from this test. No equality of train+score and total is required: the judge reports each field independently. The supplemental stage parser on `sr-54/stage-receipts` measures nominal exposure separately.
