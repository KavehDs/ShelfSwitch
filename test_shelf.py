import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pyarrow.parquet as pq

from audit import audit
from generate import generate


class ShelfTests(unittest.TestCase):
    def test_paired_data(self):
        with (
            tempfile.TemporaryDirectory() as d,
            patch(
                "generate.SPLITS",
                {"train": (0, 35), "validation": (35, 42), "test": (42, 49)},
            ),
        ):
            a, b, out = [Path(d) / x for x in ("a", "b", "out")]
            for p in (a, b):
                generate(p, stores=2, products=6)
            for path in a.glob("*/*.parquet"):
                self.assertTrue(
                    pq.read_table(path).equals(pq.read_table(b / path.relative_to(a)))
                )
            audit(a, out)
            file = a / "standard_observed/test.parquet"
            t = pq.read_table(file)
            pq.write_table(
                t.set_column(
                    t.schema.get_field_index("sales"),
                    "sales",
                    [t["sales"].to_numpy() + 1],
                ),
                file,
            )
            with self.assertRaisesRegex(ValueError, "balance"):
                audit(a, out)
            with self.assertRaises(FileExistsError):
                generate(a)

    def test_unpaired(self):
        with self.assertRaises(ValueError):
            generate("unused", products=3)
