"""Re-run the held-out evaluation and save it to docs/metrics.json:  python evaluate.py"""
import json
import os

import core

metrics = core.evaluate(core.load_data())
path = os.path.join(core.HERE, "docs", "metrics.json")
with open(path, "w") as f:
    json.dump(metrics, f, indent=2)
print(json.dumps(metrics, indent=2))
