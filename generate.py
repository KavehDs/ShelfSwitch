"""Generate paired retail worlds in bounded-memory temporal batches."""

import argparse
import json
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

WORLDS = ["standard", "generous", "tight", "delay", "no_switch", "high_switch"]
SPLITS = {"train": (0, 730), "validation": (730, 912), "test": (912, 1095)}


def generate(root, seed=314159, stores=50, products=500):
    if products % 2 or not (2 <= products <= 500 and 1 <= stores <= 50):
        raise ValueError("Use 1–50 stores and 2–500 products in pairs")
    root = Path(root)
    if root.exists():
        raise FileExistsError("Use an empty destination with a new name")
    root.mkdir(parents=True)
    rng = np.random.default_rng(seed)
    n = stores * products
    sku = np.tile(np.arange(products), stores)
    store = np.arange(stores).repeat(products)
    peer = np.arange(n) ^ 1
    base = (
        rng.lognormal(0.65, 1.05, products).clip(0.08, 24)[sku]
        * rng.uniform(0.5, 1.6, stores)[store]
    )
    price = rng.integers(150, 4900, products)[sku]
    elasticity = rng.uniform(1, 3.8, products)[sku]
    prob = rng.uniform(0.25, 0.72, products)[sku]
    target = np.ceil(np.array([4.5, 9, 2.5, 4.5, 4.5, 4.5])[:, None] * base).astype(
        np.int32
    )
    inventory = target.copy()
    pipeline = np.zeros((6, 6, n), np.int32)

    switch = np.broadcast_to(prob, target.shape).copy()
    switch[4] = 0
    switch[5] = 0.9
    # Fixed demand and shopping preferences across the supply interventions.
    promo = rng.choice(
        [0, 10, 20, 30], size=(157, products), p=[0.82, 0.06, 0.09, 0.03]
    )
    weekday = np.array([0.88, 0.89, 0.97, 1.0, 1.05, 1.24, 1.09])
    for split, (start, stop) in SPLITS.items():
        tables = ["market", "demand"] + [
            w + "_" + s for w in WORLDS for s in ("observed", "truth")
        ]
        writers = {}
        try:
            for lo in range(start, stop, 21):
                end = min(lo + 21, stop)
                data = {k: {} for k in tables}

                def save(group, data=data, **values):
                    for key, v in values.items():
                        data[group].setdefault(key, []).append(v.astype(np.int16))

                for t in range(lo, end):
                    discount = promo[t // 7, sku]
                    calendar = weekday[t % 7] * (1 + 0.17 * np.sin(2 * np.pi * t / 365))
                    traffic = rng.lognormal(-0.005, 0.1, stores)[store]
                    rate = base * calendar * traffic * (1 + elasticity * discount / 100)
                    d = rng.poisson(rate * rng.gamma(6, 1 / 6, n)).astype(np.int32)

                    receipts = pipeline[t % 6].copy()
                    pipeline[t % 6] = 0
                    available = inventory + receipts
                    first = np.minimum(available, d)
                    short = d - first
                    paid = price * (1 - discount / 100)
                    relative = np.log(paid / paid[peer])
                    willingness = np.clip(
                        switch + 0.19 * relative + (discount[peer] - discount) * 0.004,
                        0.02,
                        0.96,
                    )
                    willingness[4:] = switch[4:]
                    # Shared per-unit willingness within each matched market.
                    requests = np.zeros_like(short)
                    peak = short.max(axis=0)
                    for unit in range(int(peak.max())):
                        active = np.flatnonzero(peak > unit)
                        requests[:, active] += (short[:, active] > unit) & (
                            rng.random(len(active)) < willingness[:, active]
                        )
                    incoming = np.minimum(requests[:, peer], available - first)
                    outgoing = incoming[:, peer]
                    lost = short - outgoing
                    sales = first + incoming
                    inventory = available - sales
                    orders = np.maximum(
                        0, target - inventory - pipeline.sum(0, dtype=np.int32)
                    )
                    delayed = ((t % 91) >= 74) & (store % 3 == 0)
                    lag = np.full_like(orders, 2)
                    lag[3, delayed] = 5
                    for days in (2, 5):
                        pipeline[(t + days) % 6] += orders * (lag == days)
                    save(
                        "market",
                        price_cents=np.rint(price * (1 - discount / 100)),
                        discount_pct=discount,
                    )
                    save("demand", primary_demand=d)
                    for j, w in enumerate(WORLDS):
                        save(
                            w + "_observed",
                            opening=available[j],
                            receipts=receipts[j],
                            sales=sales[j],
                            closing=inventory[j],
                            ordered=orders[j],
                            lead_days=lag[j],
                        )
                        save(
                            w + "_truth",
                            first_filled=first[j],
                            switched_in=incoming[j],
                            switched_out=outgoing[j],
                            abandoned=lost[j],
                        )
                keys = {
                    "day": np.arange(lo, end, dtype=np.int16).repeat(n),
                    "store": np.tile(store.astype(np.int16), end - lo),
                    "sku": np.tile(sku.astype(np.int16), end - lo),
                }
                for name, cols in data.items():
                    tab = pa.table(
                        {**keys, **{k: np.concatenate(v) for k, v in cols.items()}}
                    )
                    if name not in writers:
                        folder = root / name
                        folder.mkdir(exist_ok=True)
                        writers[name] = pq.ParquetWriter(
                            folder / (split + ".parquet"),
                            tab.schema,
                            compression="zstd",
                            compression_level=2,
                        )
                    writers[name].write_table(tab)
                if (lo - start) % 105 == 0:
                    print(split, end, flush=True)
        finally:
            for w in writers.values():
                w.close()
    (root / "config.json").write_text(
        json.dumps(
            {
                "seed": seed,
                "stores": stores,
                "products": products,
                "splits": SPLITS,
                "worlds": WORLDS,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data")
    p.add_argument("--seed", type=int, default=314159)
    p.add_argument("--stores", type=int, default=50)
    p.add_argument("--products", type=int, default=500)
    generate(
        **{("root" if k == "out" else k): v for k, v in vars(p.parse_args()).items()}
    )
