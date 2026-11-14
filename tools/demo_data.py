"""Artificial fixture for software checks only; never coursework evidence."""
import argparse
import csv
import random
from pathlib import Path

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="data/raw/demo.csv")
    a = p.parse_args()
    target = Path(a.output)
    target.parent.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)
    with target.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["artwork_id", "price", "year", "area", "artist", "technique", "signature", "condition"])
        for i in range(1030):
            area = rng.uniform(100, 10000)
            artist = i % 12
            price = max(1, 100 + area * 0.5 + artist * 90 + rng.gauss(0, 70))
            writer.writerow([f"SYNTHETIC-{i}", price, rng.randint(1900, 2023), area,
                             f"artist-{artist}", "print", "signed", "good"])
