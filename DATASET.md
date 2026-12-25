---
pretty_name: ShelfSwitch
license: cc-by-4.0
tags:
- synthetic
- retail
- time-series
configs:
- config_name: standard_observed
  default: true
  data_files:
  - split: train
    path: data/standard_observed/train.parquet
  - split: validation
    path: data/standard_observed/validation.parquet
  - split: test
    path: data/standard_observed/test.parquet
- config_name: delay_observed
  data_files:
  - split: train
    path: data/delay_observed/train.parquet
  - split: validation
    path: data/delay_observed/validation.parquet
  - split: test
    path: data/delay_observed/test.parquet
- config_name: delay_truth
  data_files:
  - split: train
    path: data/delay_truth/train.parquet
  - split: validation
    path: data/delay_truth/validation.parquet
  - split: test
    path: data/delay_truth/test.parquet
- config_name: demand
  data_files:
  - split: train
    path: data/demand/train.parquet
  - split: validation
    path: data/demand/validation.parquet
  - split: test
    path: data/demand/test.parquet
- config_name: generous_observed
  data_files:
  - split: train
    path: data/generous_observed/train.parquet
  - split: validation
    path: data/generous_observed/validation.parquet
  - split: test
    path: data/generous_observed/test.parquet
- config_name: generous_truth
  data_files:
  - split: train
    path: data/generous_truth/train.parquet
  - split: validation
    path: data/generous_truth/validation.parquet
  - split: test
    path: data/generous_truth/test.parquet
- config_name: high_switch_observed
  data_files:
  - split: train
    path: data/high_switch_observed/train.parquet
  - split: validation
    path: data/high_switch_observed/validation.parquet
  - split: test
    path: data/high_switch_observed/test.parquet
- config_name: high_switch_truth
  data_files:
  - split: train
    path: data/high_switch_truth/train.parquet
  - split: validation
    path: data/high_switch_truth/validation.parquet
  - split: test
    path: data/high_switch_truth/test.parquet
- config_name: market
  data_files:
  - split: train
    path: data/market/train.parquet
  - split: validation
    path: data/market/validation.parquet
  - split: test
    path: data/market/test.parquet
- config_name: no_switch_observed
  data_files:
  - split: train
    path: data/no_switch_observed/train.parquet
  - split: validation
    path: data/no_switch_observed/validation.parquet
  - split: test
    path: data/no_switch_observed/test.parquet
- config_name: no_switch_truth
  data_files:
  - split: train
    path: data/no_switch_truth/train.parquet
  - split: validation
    path: data/no_switch_truth/validation.parquet
  - split: test
    path: data/no_switch_truth/test.parquet
- config_name: standard_truth
  data_files:
  - split: train
    path: data/standard_truth/train.parquet
  - split: validation
    path: data/standard_truth/validation.parquet
  - split: test
    path: data/standard_truth/test.parquet
- config_name: tight_observed
  data_files:
  - split: train
    path: data/tight_observed/train.parquet
  - split: validation
    path: data/tight_observed/validation.parquet
  - split: test
    path: data/tight_observed/test.parquet
- config_name: tight_truth
  data_files:
  - split: train
    path: data/tight_truth/train.parquet
  - split: validation
    path: data/tight_truth/validation.parquet
  - split: test
    path: data/tight_truth/test.parquet
---

![ShelfSwitch](cover.png)

# ShelfSwitch

[Interactive demo](https://kavehds.github.io/ShelfSwitch/) · [Source and results](https://github.com/KavehDs/ShelfSwitch)

**Kaveh Kazemi · Synthetic retail benchmark · v2**

If a shelf is empty, some shoppers leave and others buy the next product. How well can a model forecast what shoppers wanted before either event? ShelfSwitch keeps the hidden first choice available for evaluation.

Open **demo.html** locally to inspect an illustrative slice of 20 products at store 0 over days 912–932. The selected example emphasizes switching. Aggregate scores use every store and product.

## Design

50 stores × 500 SKUs × 1,095 abstract days yield **27,375,000 unique store–SKU–days**. Six matched inventory and substitution policies produce 164,250,000 dependent outcomes. Each shares the same demand, prices, promotions and per-unit switching draws. Treat comparisons as paired.

| Scenario | Target in base-demand days | Switch propensity | Delivery |
|---|---:|---|---|
| standard | 4.5 | per SKU | 2 days |
| generous | 9 | per SKU | 2 days |
| tight | 2.5 | per SKU | 2 days |
| delay | 4.5 | per SKU | 2 or 5 days |
| no_switch | 4.5 | zero | 2 days |
| high_switch | 4.5 | 90% | 2 days |

Base rates combine a clipped lognormal product effect and a store multiplier. Weekly promotions, weekday effects, annual seasonality and daily store traffic modulate a gamma–Poisson count. Discount response is SKU-specific. The discount schedule is exogenous and shared across stores.

Stock starts at the rounded-up target. Receipts arrive before direct requests. Each unmet unit has a separate chance to switch. A SKU-specific base probability (uniform from 0.25 to 0.72) shifts by 0.19 times the log price ratio of requested to alternate product and 0.004 times the alternate discount advantage in percentage points. The resulting probability is clipped to [0.02, 0.96]. The no_switch and high_switch policies override it. Each SKU has one fixed partner in the same store, computed as `sku ^ 1` in Python. Only remaining stock can accept transfers. Unfilled units are abandoned. There are no backorders. Orders restore the target after deducting closing inventory and outstanding shipments. In delay, orders placed on days with `day % 91 >= 74` at stores divisible by three arrive five days later.

## Files and keys

Each configuration has three Zstandard Parquet files under `data/<configuration>/`. Join on **day, store, sku**, all zero-based. Files are sorted in this order. All fields are signed 16-bit integers. Cast before large aggregations. There are 18,250,000 train rows (days 0–729), 4,550,000 validation rows (730–911) and 4,575,000 test rows (912–1094) per configuration. Inventory continues across split boundaries.

| Configuration | Fields and meaning |
|---|---|
| market | price_cents is the discounted unit price in fictional cents. discount_pct is the planned discount in percentage points. |
| demand | primary_demand counts requested units before stock constraints. Shared hidden target. |
| `<world>_observed` | opening includes receipts arriving that morning. sales counts all purchases. closing is unsold stock. ordered counts new end-of-day orders. lead_days applies to those orders. |
| `<world>_truth` | first_filled counts direct purchases. switched_in and switched_out count completed substitutions by destination and source respectively. abandoned counts units lost at the source. |

```python
import pyarrow.parquet as pq


def sample(group):
    return pq.read_table(
        f"data/{group}/test.parquet",
        filters=[("store", "=", 0), ("sku", "<", 2), ("day", "<", 933)],
    )


sales = sample("tight_observed")
truth = sample("tight_truth")
assert sales.select(["day", "store", "sku"]).equals(
    truth.select(["day", "store", "sku"])
)
print(sales.slice(0, 4))
```

## Forecast protocol

Forecast each next day's primary demand with a rolling origin. Use observed history through yesterday in the same world and today's known calendar and discounts. Never combine observations from different worlds as features. Never use same-day sales, closing stock, hidden flows or validation/test labels as inputs. Test history becomes observable only as days pass. Seven-day computation batches contain seven separate one-day forecasts.

Last week uses sales seven days earlier. Four weeks averages the previous four matching weekdays. Filtered excludes those ending empty and falls back to the full average if none remain.

Both Ridge (alpha 10, negative forecasts clipped to zero) and Poisson LightGBM (45 trees) train on observed standard-world sales only. Each uses 421,200 observations from days 28–729 and the same calendar, planned discount and 28-day own and paired product history. Hidden demand is used exclusively for evaluation. Both models stay fixed across scenarios.

## Results

WAPE is total absolute error divided by total requested units. Lower is better. Bias and weekly SD refer to LightGBM. Bias uses signed prediction minus demand over the same denominator. Weekly SD measures model WAPE variation in percentage points across 26 full weeks per split. The extra test day contributes to aggregate scores only.

| Scenario | Split | Lost units | Last week | Four weeks | Filtered | Ridge | LightGBM | Bias | Weekly SD (pp) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| standard | validation | 372,409 | 67.22% | 54.97% | 54.29% | 50.14% | 50.23% | -4.51% | 0.86 |
| standard | test | 122,419 | 71.75% | 58.72% | 57.95% | 53.86% | 54.43% | 2.51% | 1.32 |
| generous | validation | 7,151 | 69.04% | 55.87% | 55.76% | 51.28% | 51.24% | 0.77% | 0.92 |
| generous | test | 2,108 | 72.57% | 59.20% | 59.12% | 54.77% | 55.30% | 5.19% | 1.28 |
| tight | validation | 3,047,985 | 60.35% | 52.78% | 55.72% | 51.21% | 51.50% | -20.25% | 0.39 |
| tight | test | 1,395,208 | 66.29% | 56.33% | 57.07% | 52.49% | 53.73% | -10.83% | 0.85 |
| delay | validation | 713,815 | 67.08% | 54.87% | 54.48% | 50.18% | 50.36% | -6.39% | 0.83 |
| delay | test | 307,069 | 71.50% | 58.54% | 58.03% | 53.71% | 54.36% | 0.71% | 1.25 |
| no_switch | validation | 525,472 | 67.02% | 54.84% | 54.23% | 50.10% | 50.18% | -5.01% | 0.85 |
| no_switch | test | 183,505 | 71.62% | 58.63% | 57.90% | 53.82% | 54.37% | 2.23% | 1.32 |
| high_switch | validation | 235,478 | 67.47% | 55.11% | 54.35% | 50.18% | 50.28% | -4.08% | 0.86 |
| high_switch | test | 63,410 | 71.90% | 58.82% | 58.00% | 53.90% | 54.48% | 2.76% | 1.32 |

Ridge has lower test WAPE than LightGBM in all six scenarios. Under standard conditions it scores 53.86% versus 54.43% for LightGBM. Both models use the same features and train on the same recorded sales. In standard conditions LightGBM WAPE rises from 50.23% on validation to 54.43% on test. Under tight supply, test WAPE is 53.73% but predicted demand is 10.83% below the aggregate target. A low absolute error can coexist with systematic underordering risk.

Under tight supply the filtered estimate performs worse than the four-week mean in both splits. Filtering can select quieter days and reduces sample size. An empty shelf at closing can also mean exact fulfillment. Inspect bias alongside WAPE because suppressing large predictions may reduce absolute error while understating demand.

In test, standard records 64,070 substitutions but sells only 61,086 more units than no_switch. Transfers affect future inventory. Counting every transfer as an incremental sale would overstate the net effect.

## Independent markets

Four additional 4-store, 50-product markets run over the same timeline. Each fit uses every available training series from day 28. Entries show test LightGBM WAPE by seed. These are smaller robustness checks, not independent full-scale replications. See reports/replications.csv for weekly errors from both models.

| Scenario | 109 | 211 | 307 | 419 |
|---|---:|---:|---:|---:|
| standard | 53.99% | 55.63% | 50.23% | 57.89% |
| generous | 54.76% | 56.50% | 50.71% | 58.88% |
| tight | 52.81% | 54.81% | 49.56% | 56.88% |
| delay | 53.81% | 55.55% | 50.14% | 57.65% |
| no_switch | 53.94% | 55.54% | 50.18% | 57.81% |
| high_switch | 54.04% | 55.67% | 50.27% | 57.95% |

## Reproduce

Use Python 3.14 in a clean environment. Generate the files locally. Run from the project root.

```sh
python -m pip install -r requirements.txt
python -m unittest test_shelf
python generate.py
python audit.py
python forecast.py
python replicate.py
python build.py
```

The generator refuses to overwrite an existing data folder. For a small audit run use `python generate.py --out tiny --stores 2 --products 8` followed by `python audit.py tiny tiny_reports`. Build the card and demo with the full default release only. Check reports/checksums.sha256 against the generated files before re-running the audit, which rewrites it.

Audit checks row alignment, nonnegativity, completeness, receipts, stock continuity, pair conservation and demand accounting. reports/benchmark.csv includes empty_end (fraction closing empty) and uplift_days (number of rows with sales above primary demand). reports/supervised.csv contains block totals. reports/summary.json contains aggregate model metrics.

## Scope and limitations

Original simulation with no external transactions, customer records or scraped data. One market seed (314159), fixed pairs, static base rates, exogenous promotions and simplified lead times limit generalization. Weekly variability describes this run only. The test set is publicly specified in the design and should be treated as a benchmark, not a blind leaderboard. No real-world revenue, causal effect or deployment accuracy is established. Generated data and documentation © Kaveh Kazemi, [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Code is released under the MIT license.



