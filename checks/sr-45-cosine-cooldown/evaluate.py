"""Run the registered paired TRAIN test with the identical parent stratum scorer."""
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
CODE = HERE.parents[1]/'sr-45/cosine-cooldown'
sys.path[:0] = [str(HERE.parent/'sr-45-temp-range'), str(CODE), '/task']
import reset_pair

reset_pair.CODE = CODE
# reset_pair imports its parent code explicitly. Select treatment for every model import.
sys.path.insert(0, str(CODE))
if __name__ == '__main__':
    sys.argv.append('--copy-strata')
    reset_pair.main()
