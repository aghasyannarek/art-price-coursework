"""Conservative workbook adapter; ambiguous prices stop for inspection."""
import argparse
import csv
import hashlib
import json
import math
import re
import unicodedata
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime
from pathlib import Path

PRINT_TECHNIQUE = re.compile(r"lithograph|silkscreen|serigraph|screenprint|etching|engraving|woodcut|woodblock|gicl[eé]e|offset|photograv|photolith|heliograv|linocut|linograv|mezzotint|aquatint|drypoint|monotyp|\bprint\b")
CURRENCY_SOURCE = "https://doi.org/10.3390/app142311006"


def text(value):
    s = re.sub(r"\s+", " ", str(value if value is not None else "").strip()).casefold()
    return "" if s in {"#error!", "#n/a", "#value!", "#ref!", "n/a", "nan", "none"} else s


def numeric(value):
    if value is None or str(value).strip() == "":
        return ""
    if isinstance(value, bool):
        raise ValueError("Boolean in numeric field")
    if isinstance(value, (int, float)) and math.isfinite(value):
        return float(value)
    s = str(value).strip()
    if not re.fullmatch(r"[+-]?\d+(\.\d+)?", s):
        raise ValueError(f"Ambiguous numeric value: {s!r}; inspect decimal/thousands/currency format")
    return float(s)


def identity_text(value, artist=False):
    s = text(value)
    if artist:
        s = re.sub(r"\s*\(\d{3,4}(?:\s*[-–]\s*\d{3,4})?\)\s*$", "", s)
    s = "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c))
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", s)).strip()


def lot_id(value):
    s = str(value or "").strip()
    m = re.fullmatch(r"(\d+)(?:\.0)?", s) or re.search(r"catawiki\.com/(?:[a-z-]+/)?l/(\d+)(?:\D|$)", s, re.I)
    return m.group(1) if m else ""


def auction_date(value):
    if isinstance(value, datetime):
        return value.date().isoformat()
    for fmt in ("%Y-%m-%d %H:%M:%S", "%d-%m-%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(str(value).strip(), fmt).date().isoformat()
        except ValueError:
            pass
    return ""


def creation_year(value, sale_date):
    try:
        y = numeric(value)
        upper = int(sale_date[:4]) if sale_date else 2024
        return int(y) if y != "" and y == int(y) and 1000 <= y <= upper else ""
    except ValueError:
        return ""


def area_cm2(value):
    """Outer-area proxy: multiply the longest two axes; never interpret a scalar."""
    s = text(value)
    m = re.fullmatch(r"\s*(\d+(?:\.\d+)?)\s*[×x*]\s*(\d+(?:\.\d+)?)(?:\s*[×x*]\s*(\d+(?:\.\d+)?))?\s*(mm|cm|m)\s*", s)
    if not m:
        return ""
    sides = sorted((float(x) for x in m.groups()[:3] if x is not None), reverse=True)
    factor = {"mm": .1, "cm": 1.0, "m": 100.0}[m.group(4)]
    result = sides[0] * sides[1] * factor ** 2
    # Use the dataset publication's documented plausible area range. Preserve the
    # lot and mark this feature missing rather than removing it by outcome.
    return result if math.isfinite(result) and 10 <= result <= 10000 else ""


def assign_groups(candidates):
    """Transitive closure keeps shared lot/image/title identities in one split."""
    parent = {}

    def find(token):
        parent.setdefault(token, token)
        while parent[token] != token:
            parent[token] = parent[parent[token]]
            token = parent[token]
        return token

    for row in candidates:
        title = json.dumps([row["artist"], identity_text(row["title"])], ensure_ascii=False)
        tokens = ["title:" + title, "lot:" + row["lot_id"]]
        if row["image_id"]:
            tokens.append("image:" + row["image_id"])
        for token in tokens[1:]:
            a, b = sorted((find(tokens[0]), find(token)))
            parent[b] = a
    for row in candidates:
        row["artwork_id"] = hashlib.sha256(find("lot:" + row["lot_id"]).encode()).hexdigest()


def normalize(source, output):
    import openpyxl
    target = Path(output)
    if target.exists():
        raise ValueError("Output exists; use a new versioned filename")
    candidates, lot_prices, excluded = [], defaultdict(set), Counter()
    input_rows = 0
    with closing(openpyxl.load_workbook(source, read_only=True, data_only=True)) as workbook:
        rows = workbook["Sheet1"].iter_rows(values_only=True)
        header = [str(x or "").strip().upper() for x in next(rows)]
        required = {"ARTIST", "TITLE OF ARTWORK", "TECHNIQUE", "SIGNATURE", "CONDITION", "PRICE", "YEAR", "TOTAL_DIMENSIONS", "TOTAL DIMENSIONS", "URL", "OBJECT", "AUCTION DATE", "IMAGEID"}
        if not required.issubset(header):
            raise ValueError(f"Workbook columns need review: {header}")
        for line, values in enumerate(rows, start=2):
            if all(v is None or str(v).strip() == "" for v in values):
                continue
            input_rows += 1
            row = dict(zip(header, values))
            lot = lot_id(row["URL"])
            try:
                price = numeric(row["PRICE"])
            except ValueError as e:
                raise ValueError(f"Workbook row {line}: {e}") from e
            if lot and price != "" and price > 0:
                lot_prices[lot].add(price)
            artist, title = identity_text(row["ARTIST"], artist=True), text(row["TITLE OF ARTWORK"])
            if not artist or not title:
                excluded["missing_identity"] += 1
                continue
            technique, object_type = text(row["TECHNIQUE"]), text(row["OBJECT"])
            if not PRINT_TECHNIQUE.search(technique) or object_type not in ("", "print"):
                excluded["outside_explicit_print_scope"] += 1
                continue
            if price == "" or price <= 0:
                excluded["missing_or_nonpositive_price"] += 1
                continue
            if not lot:
                excluded["unrecognized_lot_id"] += 1
                continue
            date = auction_date(row["AUCTION DATE"])
            area = area_cm2(row["TOTAL_DIMENSIONS"])
            if area == "":
                area = area_cm2(row["TOTAL DIMENSIONS"])
            candidates.append({"lot_id": lot, "price": price, "artist": artist, "title": title,
                               "year": creation_year(row["YEAR"], date), "area": area,
                               "technique": technique, "signature": text(row["SIGNATURE"]),
                               "condition": text(row["CONDITION"]), "auction_date": date,
                               "image_id": text(row["IMAGEID"]), "source_row": line})
    conflicts = {lot for lot, prices in lot_prices.items() if len(prices) > 1}
    eligible_conflicts = {r["lot_id"] for r in candidates if r["lot_id"] in conflicts}
    excluded["conflicting_price_rows"] = sum(r["lot_id"] in conflicts for r in candidates)
    candidates = [r for r in candidates if r["lot_id"] not in conflicts]
    assign_groups(candidates)
    selected = {}
    score = lambda r: (sum(r[k] != "" for k in ("year", "area", "signature", "condition", "image_id")), -r["source_row"])
    for row in candidates:
        previous = selected.get(row["lot_id"])
        if previous is None or score(row) > score(previous):
            selected[row["lot_id"]] = row
    cleaned = sorted(selected.values(), key=lambda r: r["source_row"])
    excluded["duplicate_lot_snapshots"] = len(candidates) - len(cleaned)
    if not cleaned:
        raise ValueError("No usable rows after normalization")
    if len(cleaned) + sum(excluded.values()) != input_rows:
        raise RuntimeError("Exclusion counts do not reconcile")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["artwork_id", "price", "year", "area", "artist", "technique", "signature", "condition", "lot_id", "auction_date", "source_row", "image_id"], extrasaction="ignore")
        w.writeheader()
        w.writerows(cleaned)
    groups = Counter(r["artwork_id"] for r in cleaned)
    quality = {"source": str(source), "worksheet": "Sheet1", "input_rows": input_rows,
               "retained_rows": len(cleaned), "excluded": dict(excluded),
               "all_conflicting_price_lots": len(conflicts), "eligible_conflicting_price_lots": len(eligible_conflicts),
               "retained_unique_lots": len(selected), "retained_artwork_groups": len(groups),
               "largest_group_rows": max(groups.values()),
               "missing_retained": {k: sum(r[k] == "" for r in cleaned) for k in ("year", "area", "signature", "condition")},
               "grouping": "transitive shared normalized artist/title, canonical Catawiki lot ID, or image ID; generic titles may overgroup; residual aliases may remain",
               "currency": "EUR", "currency_source": CURRENCY_SOURCE,
               "currency_limit": "dataset publication reports EUR; workbook has no per-row currency column",
               "area_unit": "cm2 proxy: product of two longest listed axes, with cm/mm/m conversion; outside 10..10000 cm2 is missing; frame dimensions may differ from image dimensions",
               "area_bounds_source": CURRENCY_SOURCE + "#app1-applsci-14-11006",
               "year_rule": "plain integer from 1000 through auction year; ambiguous or future values treated as missing"}
    target.with_suffix(".quality.json").write_text(json.dumps(quality, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(quality, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", default="data/raw/results_2024_05_11.xlsx")
    p.add_argument("--output", default="data/raw/artworks-v2.csv")
    a = p.parse_args()
    normalize(a.input, a.output)
