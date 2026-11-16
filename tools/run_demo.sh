#!/usr/bin/env bash
set -euo pipefail

project_dir="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$project_dir"

demo_python=""
for python_candidate in \
  "$project_dir/.venv/bin/python" \
  "$project_dir/../azure-art-price-coursework/.venv/bin/python" \
  "$(command -v python3 || true)"; do
  if [[ -x "$python_candidate" ]] && "$python_candidate" -c 'import numpy, torch' >/dev/null 2>&1; then
    demo_python="$python_candidate"
    break
  fi
done

if [[ -z "$demo_python" ]]; then
  printf 'PyTorch և NumPy պարունակող Python environment չի գտնվել։ Գործարկեք bash tools/setup_local.sh։\n' >&2
  exit 1
fi
if [[ ! -f data/prepared/artworks-v4/manifest.json ]]; then
  printf 'Պատրաստված artworks-v4 տվյալները բացակայում են։ Պատրաստման հրամանները README.md-ում են։\n' >&2
  exit 1
fi

mkdir -p runs
demo_dir="$(mktemp -d "$project_dir/runs/demo-$(date +%Y%m%d-%H%M%S)-XXXXXX")"

printf '\n1. Տեղային CPU training՝ 40 epochs\n\n'
"$demo_python" -u -m src.train \
  --data data/prepared/artworks-v4 --output "$demo_dir/model" \
  --epochs 40 --global-batch 128 --width 64 \
  --learning-rate 0.001 --weight-decay 0.0001 \
  --threads 2 --seed 42 --target-transform sqrt \
  --evaluate-test --no-mlflow | tee "$demo_dir/training.log"

printf '\n2. Սլայդների չորս օրինակների prediction\n\n'
OMP_NUM_THREADS=2 "$demo_python" -m src.predict \
  --model-dir "$demo_dir/model" --input examples/presentation-artworks.csv \
  --output "$demo_dir/predictions.csv"

"$demo_python" - "$demo_dir" <<'PY'
import csv
import json
import sys
from pathlib import Path

output = Path(sys.argv[1])
run = json.loads((output / "model/run.json").read_text())
metrics = run["metrics"]
print("\n3. Արդյունքներ\n")
print(f"Ընտրված epoch՝ {metrics['best_epoch']}")
print(f"Validation RMSE՝ {metrics['validation_rmse']:.2f} EUR")
print(f"Test MAE՝ {metrics['test_mae']:.2f} EUR")
print(f"Test RMSE՝ {metrics['test_rmse']:.2f} EUR")
print(f"Test օրինակներ՝ {metrics['test_count']}")
print(f"Training time՝ {run['timing']['train_seconds']:.2f} վրկ")

with open("presentation/charts/examples.csv", newline="", encoding="utf-8") as stream:
    actuals = {row["lot_id"]: row for row in csv.DictReader(stream)}
with (output / "predictions.csv").open(newline="", encoding="utf-8") as stream:
    predictions = list(csv.DictReader(stream))

print(f"\n{'Artist':<22} {'Actual EUR':>12} {'Prediction EUR':>16} {'Error EUR':>12}")
with (output / "comparison.csv").open("w", newline="", encoding="utf-8") as stream:
    writer = csv.writer(stream)
    writer.writerow(["artwork_id", "artist", "actual_price_eur", "predicted_price_eur", "absolute_error_eur"])
    for row in predictions:
        reference = actuals[row["artwork_id"]]
        artist = reference["artist"].title()
        actual = float(reference["actual_eur"])
        predicted = float(row["predicted_price"])
        error = abs(actual - predicted)
        print(f"{artist:<22} {actual:>12.2f} {predicted:>16.2f} {error:>12.2f}")
        writer.writerow([row["artwork_id"], artist, f"{actual:.2f}", f"{predicted:.2f}", f"{error:.2f}"])

print(f"\nՊահպանված ֆայլերը՝ {output}")
PY
