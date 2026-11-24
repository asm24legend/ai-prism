"""Generate the hyperparameter table from the config that was actually used (never hand-edit)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # works as script and as `python -m tools.x`

import sys
import yaml
from src.config import DEFAULTS

cfg = {**DEFAULTS, **(yaml.safe_load(open(sys.argv[1])) or {})}
print(f"| setting | value |\n|---|---|")
for k, v in cfg.items():
    print(f"| {k} | {v} |")
