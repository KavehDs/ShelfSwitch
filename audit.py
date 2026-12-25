"""Independent, streaming audit of all persisted records and rolling forecasts."""

import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq


def require(cond, context):
    if not cond:
        raise ValueError(context)


def audit(root, out):
    config = json.loads((root / "config.json").read_text())
    out.mkdir(exist_ok=True, parents=True)
    s, p = config["stores"], config["products"]
    n = s * p
    peers = np.arange(n) ^ 1
    results = []
    for world in config["worlds"]:
        due = np.zeros((6, n), np.int32)
        last = None
        sales_history = np.zeros((28, n), np.int32)
        valid_history = np.zeros_like(sales_history, dtype=bool)
        for split, (low, high) in config["splits"].items():
            files = [
                pq.ParquetFile(root / f / (split + ".parquet"))
                for f in ("market", "demand", world + "_observed", world + "_truth")
            ]
            require(
                all(f.metadata.num_rows == (high - low) * n for f in files), "row count"
            )
            sums = np.zeros(10)
            count = 0
            for i in range(files[0].num_row_groups):
                tables = [f.read_row_group(i, use_threads=False) for f in files]
                size = len(tables[0]) // n

                def field(tab, k, size=size):
                    return tab[k].to_numpy().reshape(size, n)

                keys = [
                    np.arange(low + count, low + count + size)[:, None],
                    np.arange(n) // p,
                    np.arange(n) % p,
                ]
                for tab in tables:
                    require(
                        all(
                            np.all(field(tab, k) == v)
                            for k, v in zip(["day", "store", "sku"], keys)
                        ),
                        "keys",
                    )
                    require(
                        all(
                            not col.null_count and col.to_numpy().min() >= 0
                            for col in tab.columns
                        ),
                        "null or negative",
                    )
                _m, d, o, h = tables
                y = field(d, "primary_demand")
                sale = field(o, "sales")
                opening = field(o, "opening")
                closing = field(o, "closing")
                first = field(h, "first_filled")
                lost = field(h, "abandoned")
                switched = field(h, "switched_out")
                require(np.array_equal(opening - sale, closing), "balance")
                require(
                    np.array_equal(first, np.minimum(y, opening)),
                    "first choice priority",
                )
                require(
                    np.array_equal(first + field(h, "switched_in"), sale),
                    "sales attribution",
                )
                require(
                    np.array_equal(switched[:, peers], field(h, "switched_in")),
                    "pair conservation",
                )
                require(np.array_equal(y, first + switched + lost), "primary demand")
                require(np.all(y.sum(1) == sale.sum(1) + lost.sum(1)), "daily totals")
                if world == "no_switch":
                    require(not switched.any(), "switching disabled")
                receipts = field(o, "receipts")
                orders = field(o, "ordered")
                lag = field(o, "lead_days")
                for j in range(size):
                    t = low + count + j
                    require(
                        np.array_equal(receipts[j], due[t % 6]), "delivery schedule"
                    )
                    if last is not None:
                        require(
                            np.array_equal(opening[j], last + receipts[j]), "carryover"
                        )
                    last = closing[j].copy()
                    due[t % 6] = 0
                    expected = np.where(
                        (world == "delay")
                        & (t % 91 >= 74)
                        & ((np.arange(n) // p) % 3 == 0),
                        5,
                        2,
                    )
                    require(np.array_equal(lag[j], expected), "lead times")
                    for delay in (2, 5):
                        due[(t + delay) % 6] += orders[j] * (lag[j] == delay)
                    if split != "train":
                        ix = (t - np.array([7, 14, 21, 28])) % 28
                        lags = sales_history[ix]
                        valid = valid_history[ix]
                        plain = lags.mean(0)
                        adjusted = np.divide(
                            (lags * valid).sum(0),
                            valid.sum(0),
                            out=plain.copy(),
                            where=valid.sum(0) > 0,
                        )
                        for a, pred in enumerate([lags[0], plain, adjusted]):
                            sums[6 + a] += np.abs(pred - y[j]).sum()
                    sales_history[t % 28] = sale[j]
                    valid_history[t % 28] = closing[j] > 0
                sums[:6] += [
                    y.sum(),
                    sale.sum(),
                    lost.sum(),
                    switched.sum(),
                    (closing == 0).sum(),
                    (sale > y).sum(),
                ]
                count += size
            require(count == high - low, "split extent")
            row = {
                "world": world,
                "split": split,
                "rows": n * count,
                "primary": int(sums[0]),
                "sold": int(sums[1]),
                "lost": int(sums[2]),
                "switched": int(sums[3]),
                "empty_end": sums[4] / (n * count),
                "uplift_days": int(sums[5]),
            }
            if split != "train":
                row.update(
                    {
                        key: v / sums[0]
                        for key, v in zip(["lag7", "weekday4", "available4"], sums[6:9])
                    }
                )
            results.append(row)
            print(world, split, "passed", flush=True)
    with (out / "benchmark.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[-1].keys())
        writer.writeheader()
        writer.writerows(results)
    with (out / "checksums.sha256").open("w") as f:
        for path in sorted(root.glob("*/*.parquet")):
            with path.open("rb") as stream:
                print(
                    hashlib.file_digest(stream, "sha256").hexdigest(),
                    path.as_posix(),
                    file=f,
                )


if __name__ == "__main__":
    audit(
        Path(sys.argv[1] if len(sys.argv) > 1 else "data"),
        Path(sys.argv[2] if len(sys.argv) > 2 else "reports"),
    )
