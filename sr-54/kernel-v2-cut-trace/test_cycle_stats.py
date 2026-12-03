"""Synthetic timing fixtures; never use their numbers as speed estimates."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
from cycle_stats import ORDER, summarize

rows = []
for i in range(1,44):
    arm = ORDER[(i-1)%8]
    if i != 19:
        peak = 60 if i <= 8 or 17 <= i <= 32 or i >= 41 else 40
        rows.append((1,16384,16,i,arm,10 if arm=='A' else 8,peak))
# S2 has identical global token count to S1 but no usable cycle.
rows += [(2,32768,8,i,ORDER[(i-1)%8],1,1) for i in range(1,13)]
a,b = summarize(rows)
assert (a['eligible_cycles'],a['median_A_over_B'],a['B_faster_cycles']) == (2,1.25,2)
assert a['max_gib'] == {'A':40,'B':40}
assert b['eligible_cycles'] == 0 and 'median_A_over_B' not in b
for bad in [rows[0],(3,32768,8,1,'B',1,1),(3,32768,8,1,'A',float('nan'),1)]:
    try:
        summarize(rows+[bad])
    except ValueError:
        pass
    else:
        raise AssertionError('accepted invalid timing')
print('Pass: exclusions, incomplete cycles, stage separation and invalid-row rejection.')
