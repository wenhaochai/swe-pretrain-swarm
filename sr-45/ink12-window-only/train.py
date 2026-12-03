"""Local comparison: widen the model window without changing cost-sorted training bins."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'ink12-block6-probe'))
import train as native


if __name__ == '__main__':
    original_costs = native.compute_bin_costs

    def control_costs(bins, T, layer_windows):
        assert layer_windows == [64] * 5 + [-1] + [64] * 5 + [-1]
        return original_costs(bins, T, [32 if w == 64 else w for w in layer_windows])

    native.compute_bin_costs = control_costs
    native.main()
