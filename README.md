# Արվեստի գործերի գների կանխատեսում Azure-ում

**Հեղինակ՝ Նարեկ Աղասյան**

Իմ կուրսային աշխատանքում մշակել եմ համակարգ, որը տպագրական արվեստի գործի նկարագրությունից գնահատում է դրա հնարավոր աճուրդային վաճառքի գինը։ Պատրաստել եմ տվյալների մաքրման և բաժանման ծրագիրը, կառուցել PyTorch նեյրոնային ցանց և Azure Machine Learning-ում համեմատել նույն մոդելի ուսուցումը մեկ ու երկու մեքենայով։ Հետագայում տեղային փորձերով ուսումնասիրել եմ կանխատեսման սխալը փոքրացնելու հնարավորությունը։

Մոդելը գնահատել եմ արդեն ավարտված աճուրդների տվյալներով։ Փորձարկման օրինակի գրանցված վաճառքի գինը պահել եմ համեմատության համար և կանխատեսում ստանալիս չեմ փոխանցել մոդելին։ Ապագա աճուրդներում աշխատանքի որակը դեռ պետք է ստուգեմ նոր տվյալներով։

## Աշխատանքի նյութերը

- [Կուրսային աշխատանքի տեքստ](COURSEWORK.md)
- [Ներկայացման սլայդներ](presentation/coursework-hy.pptx)
- [Աղբյուրներ](REFERENCES.md)
- [Տվյալների պատրաստման արդյունքներ](reports/data-review.md)
- [Կանխատեսման բարելավման փորձերը](reports/model-improvement.md)
- [Կանխատեսման օրինակների թվերը](presentation/charts/examples.csv)
- [Գծապատկերների չափումները](presentation/charts/chart-data.json)
- [Azure-ի վեց գործարկումների արդյունքները](presentation/charts/azure-scaling-source.json)

## Ծրագրի կառուցվածքը

| Պանակ | Նպատակ |
|---|---|
| `src/data.py` | Տվյալների բաժանում և հատկանիշների թվային ներկայացում |
| `src/model.py` | Ցանցի կառուցվածք և գնի փոխակերպումներ |
| `src/dataset.py` | Պատրաստված տվյալների ստուգում և բեռնում |
| `src/distributed.py` | DDP գործընթացներ, համաժամեցում և ռեսուրսների չափում |
| `src/evaluation.py` | Գնի մասշտաբով MAE և RMSE |
| `src/training.py` | Ուսուցման շրջաններ և լավագույն մոդելի ընտրություն |
| `src/artifacts.py` | Մոդելի, պատմության, մետատվյալների և MLflow արդյունքների պահպանում |
| `src/train.py` | Հրամանային մուտք և ուսուցման քայլերի համակարգում |
| `src/predict.py` | Պահպանված մոդելով նոր գնի կանխատեսում |
| `tools/` | Տվյալների ներբեռնում, մաքրում և ստուգում |
| `azure/` | Հաշվարկային մեքենաների, միջավայրի և փորձերի կարգավորումներ |
| `tests/` | Ծրագրային ստուգումներ |
| `reports/` | Տվյալների ստուգումներ և մոդելի գնահատման արդյունքներ |
| `presentation/` | Ներկայացման սլայդներ և դրանց թվային հիմքը |

The [pipeline explanation and compatibility notes](#training-pipeline-architecture)
describe the refactored code for presenting and maintaining this project.

## Տեղային գործարկում

Նախագիծը պատրաստել եմ Linux միջավայրում։ Տեղադրման ծրագրում սահմանել եմ Python 3.11.14 և անհրաժեշտ գրադարանների տարբերակները։ Միջավայրի պատրաստումն ու ակտիվացումը նկարագրված են այս հրամաններով։

```bash
bash tools/setup_local.sh
source .venv/bin/activate
```

Տվյալները վերցրել եմ RepOD-ի «Art auction result of prints» հավաքածուից՝ ODbL 1.0 լիցենզիայով։ Ներբեռնման, մաքրման և ելակետային տարբերակի պատրաստման հերթականությունը հետևյալն է։

```bash
python tools/download_data.py
python tools/normalize_repod.py
python tools/prepare.py --input data/raw/artworks-v2.csv --output data/prepared/artworks-v2 --currency EUR --seed 42 --kind real
python -m tools.check_prepared
```

Մաքրումից հետո պահպանել եմ 42,246 աճուրդային գրառում։ Դրանք բաժանել եմ 29,755 ուսուցման, 6,255 ստուգման և 6,236 փորձարկման գրառումների։ Փոխակերպման կանոնները հաշվարկել եմ միայն ուսուցման մասից։ Ելակետային թվային ներկայացումն ունի 410 մուտքային արժեք։

Ելակետային մոդելի տեղային ուսուցման հրամանն է։

```bash
python -m src.train --data data/prepared/artworks-v2 --output runs/baseline --epochs 30 --global-batch 128 --width 128 --learning-rate 0.001 --weight-decay 0.0001 --threads 2 --no-mlflow
```

Յուրաքանչյուր առանձին ուսուցման համար օգտագործել եմ առանձին ելքային պանակ։ Պահպանված ելակետային մոդելով կանխատեսման հրամանն է։

```bash
python -m src.predict --model-dir runs/baseline --input examples/artworks.csv --output /tmp/artwork-predictions.csv
```

Մոդելի մուտք եմ ընտրել ստեղծման տարին, մոտավոր մակերեսը, հեղինակին, տեխնիկան, ստորագրության տվյալն ու վիճակը։ Մակերեսի միավորը սմ² է, կանխատեսման միավորը՝ EUR։ `examples/artworks.csv` ֆայլում պահել եմ հաշվարկը ցուցադրող մուտքային օրինակ։

### Բարելավված մոդելը

Տեղային փորձերում ավելացրել եմ հեղինակի ուսուցման մասի վաճառքների միջին գնի գնահատականն ու քանակը նկարագրող երկու հատկանիշ։ Գնի ուսուցման թիրախի համար ընտրել եմ `sqrt(price) / 10` փոխակերպումը։ Նոր մուտքն ունի 412 արժեք, իսկ ցանցի երկու թաքնված շերտերը՝ 64-ական միավոր։ 6,236 փորձարկման գրառումներում MAE-ն նվազել է 101.08-ից մինչև 94.92 EUR, RMSE-ն՝ 251.45-ից մինչև 242.34 EUR։ [Փորձերի պայմաններն ու սահմանափակումները](reports/model-improvement.md)

Տվյալների նոր տարբերակի պատրաստման և ընտրված կարգավորումներով ուսուցման հրամաններն են։

```bash
python tools/prepare.py --input data/raw/artworks-v2.csv --output data/prepared/artworks-v4 --currency EUR --seed 42 --kind real --artist-prior 5
python -m tools.check_prepared --prepared data/prepared/artworks-v4 --output /tmp/preparation-checks-v4.json
python -m src.train --data data/prepared/artworks-v4 --output runs/artist-reference-model --epochs 40 --global-batch 128 --width 64 --learning-rate 0.001 --weight-decay 0.0001 --threads 2 --seed 42 --target-transform sqrt --evaluate-test --no-mlflow
```

Պահպանված կանխատեսումները համեմատել եմ `runs/predictions/model-comparison.csv` ֆայլում։ Այն պարունակում է գրանցված վաճառքի գինը, նախորդ և բարելավված մոդելների կանխատեսումները և դրանց բացարձակ սխալները։ Մոդելի կշիռներն ու չափումները պահել եմ տեղային `runs/` պանակում։ Բարելավման ընթացքում կրկին օգտագործել եմ արդեն դիտված փորձարկման հավաքածուն, ուստի այս համեմատությունը ներկայացնում եմ որպես հետազոտական արդյունք։

## Azure-ի գործարկում

Azure-ի փորձերը կազմակերպել եմ պաշտոնական CLI-ով և `ml` ընդլայնմամբ։ Ստորև պահել եմ միջավայրի վերարտադրման հրամանները։ Դրանք ստեղծում և օգտագործում են վճարովի ամպային ռեսուրսներ։

Azure-ում համեմատել եմ 410 մուտքով ելակետային ցանցի ուսուցումը։ 412 մուտքով բարելավման փորձերը կատարել եմ իմ տեղային համակարգչով։

### Միջավայրի պատրաստում

Աշխատանքի համար օգտագործել եմ `rg-art-coursework` ռեսուրսների խումբը և `ml-art-coursework` աշխատանքային միջավայրը։ Հաշվարկային մեքենաները գործարկել եմ North Europe տարածաշրջանում։ Երկու `Standard_DS2_v2` մեքենան միասին պահանջում են չորս պրոցեսորային միջուկի հասանելի քվոտա։ Նոր միջավայրի ստեղծման հրամաններն են։

```bash
az login
az extension add --name ml
az group create --name rg-art-coursework --location northeurope
az ml workspace create --file azure/workspace.yaml -g rg-art-coursework
az ml compute create --file azure/compute.yaml -g rg-art-coursework -w ml-art-coursework
az ml environment create --file azure/environment.yaml -g rg-art-coursework -w ml-art-coursework
az ml data create --file azure/data.yaml -g rg-art-coursework -w ml-art-coursework
```

Հաշվարկային խմբի սահմանները սահմանել եմ 0–2 հանգույց։ Գործարկումների միջև այն կարող է իջնել մինչև զրո ակտիվ հանգույց։

### Ուսուցման գործարկում

Գործարկումների հետ կապել եմ կոդի Git տարբերակը։ Երկու շրջանով նախնական ստուգման հրամանում այն փոխանցվում է `--set` դաշտով։

```bash
az ml job create --file azure/jobs/smoke.yaml -g rg-art-coursework -w ml-art-coursework --set environment_variables.COURSEWORK_GIT_COMMIT="$(git rev-parse HEAD)" --stream
```

Մեկ մեքենայի համար սահմանել եմ `azure/jobs/baseline.yaml`, երկու մեքենայի համար՝ `azure/jobs/ddp.yaml` կարգավորումները։ Համեմատության երեք զույգ կրկնություններում օգտագործել եմ նույն 42, 43 և 44 սկզբնական արժեքները։ Դրանք հրամանում փոխանցվում են `inputs.seed=42`, `inputs.seed=43` կամ `inputs.seed=44` արժեքով՝ `--set`-ի հաջորդ դաշտում։

Պարամետրերի որոնումը սահմանել եմ առանձին փորձով՝ վեց ուսուցմամբ և առավելագույնը երկու միաժամանակյա գործարկմամբ։

```bash
az ml job create --file azure/jobs/sweep.yaml -g rg-art-coursework -w ml-art-coursework --set trial.environment_variables.COURSEWORK_GIT_COMMIT="$(git rev-parse HEAD)" --stream
```

Գործարկման կարգավորումները, չափումները և մոդելի ֆայլերը պահպանել եմ Azure Machine Learning Studio-ի Jobs բաժնում։ Կարգավիճակի CLI հարցման ձևը հետևյալն է, որտեղ `JOB_NAME`-ը տվյալ գործարկման անունն է։

```bash
az ml job show --name JOB_NAME -g rg-art-coursework -w ml-art-coursework --query status -o tsv
```

## Ծրագրային ստուգումներ

```bash
python -m unittest discover -s tests -v
```

Ծրագրային ստուգումներով ընդգրկել եմ տվյալների մաքրումը, խմբային բաժանումը, հատկանիշների պատրաստումը և ուսուցման աշխատանքը։

## Training pipeline architecture

The refactoring separates the steps of the existing experiment. The network,
features, splits, numerical operations, optimizer settings, and checkpoint format
are preserved. No additional package is required.

```text
src/
    __init__.py
    data.py          # Existing preparation and global-batch algorithm
    dataset.py       # Validation and loading of prepared arrays
    model.py         # Network and price transformations
    distributed.py   # Gloo workers, synchronization, resources, cleanup
    evaluation.py    # MAE/RMSE in the original price units
    training.py      # Optimization loop and best validation checkpoint
    artifacts.py     # Checkpoint, history, metadata, environment, MLflow
    train.py         # Existing training CLI and pipeline coordination
    predict.py       # Existing prediction CLI and input validation
```

`train.py` is the coordinator. It reads the arguments, applies the random seeds
and deterministic settings, starts the workers, loads the prepared data, calls
the training loop, and requests artifact saving. Cleanup runs in a `finally`
block, so an ordinary Python exception also releases the process group.

`data.py` still owns the original scientific data preparation: artwork-group
splitting, train-only fitting, missing-value handling, categorical encoding,
optional artist references, and shuffled global batches. `dataset.py` reads its
outputs and verifies every checksum before loading train and validation arrays.
The test checksum is also verified when test evaluation is disabled, but its
arrays are loaded only with `--evaluate-test`. Nothing is refitted during loading
or prediction.

`model.py` builds the original network:
`features → Linear(width) → ReLU → Linear(width) → ReLU → Linear(1)`.
The training target is either `log1p(price)` or `sqrt(price) / 10`, computed with
the original float32 cast placement. Predictions return to the price scale in
float64 through `max(expm1(output), 0)` or `max(output, 0)² × 100`. The second
formula clamps before squaring; negative network outputs therefore predict zero.
There is no fitted upper price cap.

`training.py` performs one epoch at a time with AdamW and mean MSE on transformed
targets. An epoch is one pass through the retained full global batches. It then
asks `evaluation.py` to measure validation errors in the original price units.
It copies weights whenever validation RMSE strictly improves and restores those
weights after the last epoch. A tie keeps the earlier checkpoint. Test metrics,
when requested, are calculated after this selection and do not select weights.

`evaluation.py` adds absolute errors, squared errors, and sample counts. It
computes `MAE = sum(abs(error)) / count` and
`RMSE = sqrt(sum(error²) / count)`. Across workers it sums these quantities before
dividing; averaging per-worker RMSE would be incorrect for unequal partitions.

`distributed.py` identifies each worker by its **rank**, an integer starting at
zero. **World size** is the total number of workers. With a global batch of 128
and two workers, each worker trains on 64 different examples in each step.
DDP averages their gradients. Equal local batch sizes preserve the global mean
loss calculation. The existing batching algorithm discards the same incomplete
last global batch for every world size and never pads training examples.

For evaluation, rank 0 handles indices `0, world_size, 2*world_size, ...`, rank 1
starts at index 1, and so on. Each sample is counted once, including when the
sample count is not divisible by world size. Evaluation uses the underlying
network rather than the DDP wrapper because workers can have different numbers
of evaluation batches. CPU time and peak process memory are collected from all
ranks; physical node count comes from hostnames rather than worker count.

`artifacts.py` lets rank zero save the same six files:

- `model.pt`: selected state dictionary, input size, width, target transform,
  and dataset checksum.
- `features.json` and `manifest.json`: byte-for-byte copies of the dataset artifacts.
- `history.json`: validation MAE/RMSE for each epoch.
- `run.json`: configuration, selected metrics, timings, resources, versions,
  Azure job identity, and Git commit.
- `pip-freeze.txt`: installed package versions.

MLflow retains the original parameter names, metric names and steps, and the
`coursework` artifact directory. Only rank zero starts/logs/ends a run. An active
Azure ML run is reused as before. `--no-mlflow` remains an explicit offline option.

`predict.py` loads a trusted checkpoint on CPU and uses its saved feature
configuration. It validates the CSV columns and row structure, applies the
existing encoder, converts outputs back to prices, and writes
`artwork_id,predicted_price` in input order. Prices must be finite and nonnegative.
Missing or empty artwork identifiers use their original zero-based row fallback.
Empty numeric cells still use the saved imputation rules.

### Compatibility and failure-handling changes

All training/prediction flags and defaults remain unchanged. Imports of
`model_for`, `training_target`, `price_from_output`, `evaluate`, `barrier`, and
`reduce_max` from `src.train` still work. New code should import these from their
own modules. Sequential layer indices and checkpoint dictionary keys are
unchanged. Checkpoints without `target_transform` still default to `log1p`.

The following changes fix failure handling or reject invalid inputs earlier;
they do not change the calculations for valid experiments:

- Previously, a rank-zero output/MLflow exception could leave other ranks waiting
  at a collective. Workers now exchange error descriptions after local loading,
  output setup, evaluation, epoch logging, checkpoint restoration, and saving.
  Every worker enters these exchanges in the same order.
- Process groups are now destroyed on failure as well as success, without a
  cleanup barrier that could wait for an already-failed worker. MLflow runs are
  closed as failed when possible, and cleanup errors preserve the original error.
- NaN/infinite hyperparameters, missing manifest checksums, malformed arrays,
  count/feature mismatches, malformed CSV rows, incompatible feature encoders,
  and mismatched prediction counts now receive explicit validation errors.
- Repeated training calls keep the required interop thread count of one without
  trying to reset an already-configured PyTorch thread pool.

Errors during a DDP constructor, forward/backward collective, process death, or
network failure still rely on the original ten-minute Gloo timeout and launcher
supervision. Local error exchanges cannot recover a missing worker. All workers
must use the same CLI configuration and dataset. Synchronization adds some
coordination overhead, so elapsed times need not match pre-refactoring runs.

Git metadata still records HEAD (or `COURSEWORK_GIT_COMMIT`), which by itself does
not identify uncommitted source changes. Peak RSS retains the original Linux
`resource.getrusage` units and is process memory, not a machine-wide measurement.

### Running and checking the refactored pipeline

Use a **new output directory for every training run**. For the prepared v4 dataset:

```bash
python -m src.train --data data/prepared/artworks-v4 --output runs/refactored-example --epochs 40 --global-batch 128 --width 64 --learning-rate 0.001 --weight-decay 0.0001 --threads 2 --seed 42 --target-transform sqrt --evaluate-test --no-mlflow
python -m src.predict --model-dir runs/refactored-example --input examples/artworks.csv --output /tmp/refactored-predictions.csv
```

To run the same training with two local CPU workers:

```bash
python -m torch.distributed.run --standalone --nproc_per_node=2 -m src.train --data data/prepared/artworks-v4 --output runs/refactored-ddp-example --epochs 40 --global-batch 128 --width 64 --learning-rate 0.001 --weight-decay 0.0001 --threads 2 --seed 42 --target-transform sqrt --evaluate-test --no-mlflow
```

Omit `--no-mlflow` to enable tracking. Azure ML YAML files require **no changes**:
`python -m src.train`, the Gloo backend, environment variables, parameters, and
artifacts remain compatible, and `code: ../../` includes all new source modules.
The existing `azure/data.yaml` still points to local `artworks-v2`; this checkout
currently contains v3/v4. Recreating that data asset locally requires preparing
v2 first, as in the original instructions. This refactor does not replace the
registered dataset or change the Azure experiment configuration.

```bash
python -m compileall -q src tests tools
python -m unittest discover -s tests -v
```

The tests include both transforms, checkpoint and legacy loading, prediction CSV
values, dataset integrity, one-process training, and local MLflow tracking when
installed. Real two-worker tests cover both transforms and one-rank failures in
loading, output setup, evaluation, epoch logging, and artifact saving. They are
explicitly skipped if Gloo or local sockets are unavailable; the distributed
unit tests using mocked collectives do not establish real DDP correctness.

During this refactor, original and new single-process runs matched exactly for
both transforms on the same synthetic fixture. A full 40-epoch sqrt run on the
real v4 data also matched every checkpoint tensor, every validation-history
record, the selected epoch (29), and final metrics: MAE 94.91816236190864 and
RMSE 242.33510576982383 across 6,236 test rows. Both existing saved-model example
predictions were unchanged. Temporary comparison outputs were kept under `/tmp`;
existing datasets, experiment outputs, and presentation files were not modified.
The [validation record](reports/refactoring-validation.json) records actual test
results and environment limitations. Azure multi-node execution was not run.

Pre-push validation in an environment permitting local sockets subsequently
passed all 42 tests without skips. This included real two-process Gloo training
for both target transforms and coordinated failures during dataset loading,
output setup, evaluation, epoch logging, and artifact saving. Both workers
confirmed process-group cleanup in each injected failure case. These are local
two-process results; Azure multi-node execution remains untested in this refactor.
