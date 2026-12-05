import sys
from pathlib import Path

import numpy as np

from benchmarks import datasets
from fvhd import FVHD

data = datasets.load("mnist", root=Path(sys.argv[1]), max_samples=60000)
options = {"none": {"mutual_neighbors_epochs": None}, "nospread": {"spread": None}, "default": {}}
out = {name: FVHD(device="mps", random_state=0, verbose=False, **kw).fit_transform(data.X) for name, kw in options.items()}
np.savez(sys.argv[2], y=data.labels.astype(int), **out)
