"""Compile the dataset card and a self-contained offline explorer."""

import csv
import json
import statistics
from pathlib import Path

import pyarrow.parquet as pq

data = Path("data")
reports = Path("reports")
cfg = json.loads((data / "config.json").read_text())
meta = [
    "---",
    "pretty_name: ShelfSwitch",
    "license: cc-by-4.0",
    "tags:",
    "- synthetic",
    "- retail",
    "- time-series",
    "configs:",
]
for name in ["standard_observed"] + sorted(
    p.name for p in data.iterdir() if p.is_dir() and p.name != "standard_observed"
):
    meta.append("- config_name: " + name)
    if name == "standard_observed":
        meta.append("  default: true")
    meta.append("  data_files:")
    for split in cfg["splits"]:
        meta.extend(
            ["  - split: " + split, "    path: data/" + name + "/" + split + ".parquet"]
        )
meta.append("---")


def sample(group, col):
    file = pq.ParquetFile(data / group / "test.parquet")
    return file.read_row_group(0, columns=[col])[col].to_numpy().reshape(21, -1)[:, :20]


primary = sample("demand", "primary_demand")
records = {}
scores = {}
summary = []
table = [
    "| Scenario | Split | Lost units | Last week | Four weeks | Filtered | Ridge | LightGBM | Bias | Weekly SD (pp) |",
    "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
]
with (reports / "supervised.csv").open() as f:
    blocks = list(csv.DictReader(f))
with (reports / "benchmark.csv").open() as f:
    for row in csv.DictReader(f):
        w, k = row["world"], row["split"]
        if k == "train":
            continue
        b = [r for r in blocks if r["world"] == w and r["split"] == k]
        y = int(row["primary"])
        assert sum(int(r["units"]) for r in b) == y

        def ratio(key, b=b, y=y):
            return sum(float(r[key]) for r in b) / y

        assert abs(ratio("lag7_error") - float(row["lag7"])) < 1e-10
        weekly = [
            float(r["absolute_error"]) / int(r["units"])
            for r in b
            if int(r["end"]) - int(r["start"]) == 6
        ]
        assert len(weekly) == 26
        sd = 100 * statistics.stdev(weekly)
        metrics = [float(row[key]) for key in ("lag7", "weekday4", "available4")] + [
            ratio("ridge_error"),
            ratio("absolute_error"),
        ]
        bias = ratio("signed_error")
        summary.append(
            {
                "world": w,
                "split": k,
                "ridge_wape": metrics[-2],
                "model_wape": metrics[-1],
                "bias": bias,
                "weekly_sd_pp": sd,
            }
        )
        table.append(
            f"| {w} | {k} | {int(row['lost']):,} | "
            + " | ".join(f"{n:.2%}" for n in metrics + [bias])
            + f" | {sd:.2f} |"
        )
        if k == "test":
            scores[w] = metrics + [bias]
            columns = [primary, sample(w + "_observed", "sales")] + [
                sample(w + "_truth", c)
                for c in ("switched_in", "switched_out", "abandoned")
            ]
            records[w] = [
                [list(map(int, r)) for r in zip(*(c[:, i] for c in columns))]
                for i in range(20)
            ]
(reports / "summary.json").write_text(json.dumps(summary, indent=2))
Path("demo.html").write_text(
    Path("explorer.html")
    .read_text(encoding="utf8")
    .replace("__DATA__", json.dumps(records))
    .replace("__SCORES__", json.dumps(scores)),
    encoding="utf8",
)
print(*table, sep="\n")
with (reports / "replications.csv").open() as f:
    runs = list(csv.DictReader(f))
seedtable = ["| Scenario | 109 | 211 | 307 | 419 |", "|---|---:|---:|---:|---:|"]
for world in cfg["worlds"]:
    line = [world]
    for seed in [109, 211, 307, 419]:
        sample_rows = [
            r
            for r in runs
            if r["seed"] == str(seed) and r["world"] == world and r["split"] == "test"
        ]
        assert len(sample_rows) == 27
        line.append(
            "{:.2%}".format(
                sum(float(r["absolute_error"]) for r in sample_rows)
                / sum(int(r["units"]) for r in sample_rows)
            )
        )
    seedtable.append("| " + " | ".join(line) + " |")
Path("index.html").write_bytes(Path("demo.html").read_bytes())
Path("DATASET.md").write_text(
    "\n".join(meta)
    + "\n\n"
    + Path("CARD.md")
    .read_text(encoding="utf8")
    .replace("{{seeds}}", "\n".join(seedtable))
    .replace("{{results}}", "\n".join(table)),
    encoding="utf8",
)


Path("README.md").write_text(
    Path("DATASET.md").read_text(encoding="utf8").split("---\n", 2)[2].lstrip(),
    encoding="utf8",
)
