import csv
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import openpyxl

from tools.normalize_repod import area_cm2, assign_groups, creation_year, identity_text, lot_id, normalize


class NormalizeTests(unittest.TestCase):
    def test_dimension_units_and_depth_order(self):
        for raw, expected in [("70×50×0.1 cm", 3500), ("3×44×34 cm", 1496),
                              ("700x500 mm", 3500), ("0.7x0.5 m", 3500)]:
            self.assertAlmostEqual(area_cm2(raw), expected)
        for raw in [None, "3500", "0×0×2 cm", "70x50 inches", "about 50 cm", "9999999x99999 cm", "0.01x0.01 cm"]:
            self.assertEqual(area_cm2(raw), "")

    def test_years_and_canonical_identities(self):
        self.assertEqual(creation_year("1970.0", "2023-05-01"), 1970)
        for raw in [1, 2029, "ca. 1970", "1900-1910", "#ERROR!"]:
            self.assertEqual(creation_year(raw, "2023-05-01"), "")
        self.assertEqual(lot_id(60427311.0), "60427311")
        self.assertEqual(lot_id("https://www.catawiki.com/en/l/60427311-title"), "60427311")
        self.assertEqual(identity_text("Salvador Dalí (1904-1989)", artist=True), "salvador dali")

    def test_transitive_groups_cover_titles_lots_and_images(self):
        rows = [{"artist": "artist", "title": "A", "lot_id": "1", "image_id": "photo-a"},
                {"artist": "artist", "title": "B", "lot_id": "2", "image_id": "photo-a"},
                {"artist": "artist", "title": "B", "lot_id": "3", "image_id": "photo-b"},
                {"artist": "other", "title": "C", "lot_id": "4", "image_id": ""}]
        assign_groups(rows)
        self.assertEqual(len({r["artwork_id"] for r in rows[:3]}), 1)
        self.assertNotEqual(rows[0]["artwork_id"], rows[3]["artwork_id"])

    def test_workbook_scope_conflicts_duplicates_and_grouping(self):
        columns = ["ARTIST", "TITLE OF ARTWORK", "TECHNIQUE", "SIGNATURE", "CONDITION", "PRICE", "YEAR",
                   "TOTAL_DIMENSIONS", "TOTAL DIMENSIONS", "URL", "OBJECT", "AUCTION DATE", "ImageId"]

        def record(lot, title="A", price=100, **changes):
            r = dict(zip(columns, ["Salvador Dalí (1904-1989)", title, "Lithograph", "Hand signed", "Good condition",
                                   price, 1970, "70×50×0.1 cm", None, lot, "Print", "2023-01-01", f"image-{lot}"]))
            r.update(changes)
            return [r[c] for c in columns]

        records = [record(1001),
                   record("https://www.catawiki.com/en/l/1001-title", YEAR=None, CONDITION=None),
                   record(1002, price=120, ARTIST="Salvador Dali"),
                   record(1003, title="B", price=200), record(1003, title="B", price=250),
                   record(1004, title="C", OBJECT="Painting", TECHNIQUE="Oil on canvas"),
                   record(1005, ARTIST=None),
                   record(1006, title="D", YEAR=2030, TOTAL_DIMENSIONS="unparsed"),
                   record(1007, title="E", OBJECT=None)]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            source, output = root / "raw.xlsx", root / "clean.csv"
            book = openpyxl.Workbook()
            book.active.title = "Sheet1"
            book.active.append(columns)
            for row in records:
                book.active.append(row)
            book.save(source)
            book.close()
            with redirect_stdout(StringIO()):
                normalize(source, output)
            with output.open() as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), 4)
            self.assertEqual(rows[0]["year"], "1970")
            self.assertEqual(rows[0]["artwork_id"], rows[1]["artwork_id"])
            self.assertNotIn("1003", {r["lot_id"] for r in rows})
            quality = json.loads(output.with_suffix(".quality.json").read_text())
            self.assertEqual(sum(quality["excluded"].values()) + len(rows), len(records))
            self.assertEqual(quality["eligible_conflicting_price_lots"], 1)
            self.assertEqual(quality["missing_retained"]["year"], 1)
