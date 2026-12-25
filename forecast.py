"""Fit both models on observed standard-world sales only."""

import csv
import json
import sys
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pyarrow.parquet as pq
from sklearn.linear_model import Ridge

root = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
cfg = json.loads((root / "config.json").read_text())
N = cfg["stores"] * cfg["products"]


def matrix(group, split, field):
    return (
        pq.read_table(root / group / (split + ".parquet"), columns=[field])[field]
        .to_numpy()
        .reshape(-1, N)
    )


def features(t, idx, sales, closed, discount):
    other = idx ^ 1
    cols = [np.full(len(idx), t % 7), discount[t, idx], discount[t, other]]
    for lag in (1, 7, 14, 21, 28):
        cols.extend([sales[t - lag, idx], closed[t - lag, idx], discount[t - lag, idx]])
    for ids in [idx, other]:
        prior = np.arange(t - 28, t)[:, None]
        hist = sales[prior, ids]
        promo = discount[prior, ids]
        empty = closed[prior, ids]
        cols.extend(
            [
                hist.mean(0),
                hist.std(0),
                hist[-7:].mean(0),
                promo.mean(0),
                empty.mean(0),
                hist[::7].mean(0),
            ]
        )
    return np.column_stack(cols).astype("float32")


def panel(name, key):
    return np.concatenate([matrix(name, k, key) for k in cfg["splits"]])


def observed(world):
    return panel(world + "_observed", "sales"), panel(
        world + "_observed", "closing"
    ) == 0


discount = panel("market", "discount_pct")
sales, closed = observed("standard")
rng = np.random.default_rng(42)
train_y = sales[: cfg["splits"]["train"][1]]
X = []
Y = []
for day in range(28, len(train_y)):
    ids = rng.choice(N, min(N, 600), replace=False)
    X.append(features(day, ids, sales, closed, discount))
    Y.append(train_y[day, ids])
model = lgb.LGBMRegressor(
    n_estimators=45,
    num_leaves=31,
    learning_rate=0.09,
    objective="poisson",
    random_state=42,
    deterministic=True,
    force_col_wise=True,
    verbosity=-1,
    n_jobs=3,
)
ridge = Ridge(alpha=10).fit(np.vstack(X).astype("float64"), np.concatenate(Y))
model.fit(np.vstack(X), np.concatenate(Y))
print("Fit completed", flush=True)
rows = []
for world in cfg["worlds"]:
    sales, closed = observed(world)
    for split in ["validation", "test"]:
        lo, hi = cfg["splits"][split]
        actual = matrix("demand", split, "primary_demand")
        for start in range(lo, hi, 7):
            end = min(start + 7, hi)
            batch = np.vstack(
                [
                    features(i, np.arange(N), sales, closed, discount)
                    for i in range(start, end)
                ]
            )
            pred = model.booster_.predict(batch, num_threads=3).reshape(-1, N)
            y = actual[start - lo : end - lo]
            linear = ridge.predict(batch).reshape(-1, N).clip(0) - y
            diff = pred - y
            rows.append(
                [
                    world,
                    split,
                    start,
                    end - 1,
                    int(y.sum()),
                    float(abs(diff).sum()),
                    float(diff.sum()),
                    float(abs(linear).sum()),
                    float(linear.sum()),
                    float(abs(sales[start - 7 : end - 7] - y).sum()),
                ]
            )
        print(world, split, flush=True)
with open(
    Path(sys.argv[2] if len(sys.argv) > 2 else "reports") / "supervised.csv",
    "w",
    newline="",
) as f:
    w = csv.writer(f)
    w.writerow(
        [
            "world",
            "split",
            "start",
            "end",
            "units",
            "absolute_error",
            "signed_error",
            "ridge_error",
            "ridge_signed",
            "lag7_error",
        ]
    )
    w.writerows(rows)
