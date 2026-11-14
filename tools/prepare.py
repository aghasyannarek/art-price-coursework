import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.data import prepare

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--currency", required=True, help="Verified currency code, or UNKNOWN for development")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--kind", choices=["real", "synthetic"], default="real")
    p.add_argument("--max-categories", type=int, default=128, help="Retained training categories per text field")
    p.add_argument("--artist-prior", type=float, help="Add grouped training-only artist price/count references")
    a = p.parse_args()
    print(prepare(a.input, a.output, a.currency, a.seed, a.kind, a.max_categories, a.artist_prior))
