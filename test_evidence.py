"""Independently check the public explorer without loading the training data."""
import csv
import json
import unittest
from pathlib import Path


class Evidence(unittest.TestCase):
    def test_delivery(self):
        html = Path("index.html").read_text(encoding="utf8")
        self.assertEqual(html, Path("demo.html").read_text(encoding="utf8"))
        raw, rest = html.split("const data=", 1)[1].split(", scores=", 1)
        values = json.loads(raw)
        scores = json.loads(rest.split(", w=document", 1)[0])
        template = Path("explorer.html").read_text(encoding="utf8")
        self.assertEqual(html, template.replace("__DATA__", raw).replace("__SCORES__", json.dumps(scores)))
        self.assertEqual(len(values), 6)
        self.assertEqual(set(values), set(scores))
        for products in values.values():
            self.assertEqual(len(products), 20)
            for i, series in enumerate(products):
                self.assertEqual(len(series), 21)
                for day, (demand, sold, incoming, outgoing, lost) in enumerate(series):
                    self.assertEqual(sold, demand - outgoing - lost + incoming)
                    self.assertEqual(incoming, products[i ^ 1][day][3])
                    self.assertGreaterEqual(min(demand, sold, incoming, outgoing, lost), 0)
        def rows(name):
            with Path("reports", name).open() as file:
                return list(csv.DictReader(file))
        blocks = rows("supervised.csv")
        summary = json.loads(Path("reports/summary.json").read_text())
        for record in rows("benchmark.csv"):
            w, split = record["world"], record["split"]
            if split == "train":
                continue
            group = [b for b in blocks if (b["world"], b["split"]) == (w, split)]
            total = sum(int(b["units"]) for b in group)
            self.assertEqual(total, int(record["primary"]))
            actual = next(a for a in summary if (a["world"], a["split"]) == (w, split))
            expected = [float(record[x]) for x in ("lag7", "weekday4", "available4")]
            for key, col in zip(("ridge_wape", "model_wape", "bias"),
                                ("ridge_error", "absolute_error", "signed_error")):
                val = sum(float(b[col]) for b in group) / total
                self.assertAlmostEqual(val, actual[key], places=9)
                expected.append(val)
            if split == "test":
                self.assertEqual(len(scores[w]), 6)
                for a, b in zip(expected, scores[w]):
                    self.assertAlmostEqual(a, b, places=9)
