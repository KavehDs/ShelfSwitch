"""Paired sensitivity study with four smaller independent markets."""

import csv
import subprocess
import sys
import tempfile
from pathlib import Path

from generate import generate

rows = []
for seed in (109, 211, 307, 419):
    with tempfile.TemporaryDirectory() as d:
        folder = Path(d) / "data"
        generate(folder, seed, 4, 50)
        subprocess.run([sys.executable, "forecast.py", str(folder), d], check=True)
        with (Path(d) / "supervised.csv").open() as f:
            for r in csv.DictReader(f):
                rows.append(dict(seed=seed, **r))
Path("reports").mkdir(exist_ok=True)
with open("reports/replications.csv", "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0])
    w.writeheader()
    w.writerows(rows)
