"""sr-72 bench job: train.py runs kernel benchmarks only and saves no model, so there is nothing to score."""


def load(out_dir, device):
    raise RuntimeError("sr-72 bench job: no model was trained (see the train.py log for the benchmark summary)")
