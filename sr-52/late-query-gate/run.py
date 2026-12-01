"""Run the matched shared-query gate comparison with gates in blocks 2–8."""
from pathlib import Path
import runpy


if __name__=='__main__':
    study=Path(__file__).resolve().parents[1]/'first-query-gate/run.py'
    runpy.run_path(str(study))['main'](blocks=range(1,8))
