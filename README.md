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
- [Բոլոր փորձարկման կանխատեսումների գծապատկերը](presentation/charts/01-actual-vs-predicted.png)
- [6 236 փորձարկման գրառումների վաճառքի գները, կանխատեսումներն ու սխալները](presentation/charts/test-predictions.csv)
- [Գծապատկերների չափումները](presentation/charts/chart-data.json)
- [Azure-ի վեց գործարկումների արդյունքները](presentation/charts/azure-scaling-source.json)

Փորձարկման գների աղբյուրը RepOD-ի «Art auction result of prints» հավաքածուն է՝ ODbL 1.0 լիցենզիայով։ Կանխատեսումների աղյուսակում ներառել եմ միայն փորձարկման բաժնի գրառումները։ [Տվյալների սկզբնաղբյուրը](https://doi.org/10.18150/AEQF8C)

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

[Training pipeline-ի կառուցվածքի և համատեղելիության բացատրությունը](#training-pipeline-ի-կառուցվածքը)
օգնում է հասկանալ refactoring-ից հետո կոդի աշխատանքը՝ նախագիծը ներկայացնելու և հետագայում փոփոխելու համար։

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

### Ներկայացման training demo

Demo-ն գործարկվում է մեկ հրամանով։ Script-ը գտնում է տեղադրված Python environment-ը,
կատարում 40-epoch training-ը, ընտրում լավագույն checkpoint-ը և հաշվում սլայդների չորս օրինակների
predictions-ը։ Յուրաքանչյուր գործարկման համար ստեղծվում է առանձին output պանակ։

```bash
bash tools/run_demo.sh
```

Տերմինալում յուրաքանչյուր epoch-ից հետո երևում են `validation_rmse` և `validation_mae` արժեքները։
Վերջում ցուցադրվում են ընտրված epoch-ը, վերջնական metrics-ը և իրական ու կանխատեսված գների աղյուսակը։
`runs/demo-...` պանակում պահպանվում են `model/`, `training.log`, `predictions.csv` և `comparison.csv`
արդյունքները։ Script-ը օգտագործում է պատրաստված `artworks-v4` տվյալները։
`examples/presentation-artworks.csv`-ը պարունակում է գործերի հատկանիշները, իսկ գրանցված վաճառքի գները
պահված են `presentation/charts/examples.csv`-ում։ Այս demo-ն կրկնում է ընտրված կարգավորումներով փորձը
տեղային CPU-ի վրա։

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

## Training pipeline-ի կառուցվածքը

Refactoring-ի ընթացքում փորձի առանձին քայլերը բաժանել եմ տարբեր modules-ի միջև։
Պահպանել եմ network-ը, features-ը, տվյալների splits-ը, թվային հաշվարկները,
optimizer-ի կարգավորումները և checkpoint-ի ձևաչափը։ Օգտագործվում են նախագծում արդեն եղած packages-ը։

```text
src/
    __init__.py
    data.py          # Տվյալների պատրաստում և global batch-երի կազմում
    dataset.py       # Պատրաստված arrays-ի ստուգում և բեռնում
    model.py         # Network-ի կառուցվածք և գնի փոխակերպումներ
    distributed.py   # Gloo workers, համաժամեցում, ռեսուրսների չափում և փակում
    evaluation.py    # MAE/RMSE՝ գնի սկզբնական միավորներով
    training.py      # Ուսուցման ընթացք և լավագույն validation checkpoint-ի ընտրություն
    artifacts.py     # Checkpoint, history, metadata, environment և MLflow
    train.py         # Ուսուցման CLI և pipeline-ի քայլերի կազմակերպում
    predict.py       # Կանխատեսման CLI և մուտքային տվյալների ստուգում
```

`train.py`-ը կազմակերպում է ամբողջ աշխատանքը։ Այն կարդում է arguments-ը, սահմանում է random seeds-ը
և deterministic կարգավորումները, գործարկում է workers-ը, բեռնում պատրաստված տվյալները,
կանչում training loop-ը և սկսում artifacts-ի պահպանումը։ Cleanup-ը կատարվում է `finally`
բլոկում, ուստի սովորական Python exception-ի դեպքում ևս process group-ը փակվում է։

`data.py`-ում սահմանված է տվյալների պատրաստումը՝ artwork group-երով բաժանումը,
միայն train մասով fitting-ը, missing values-ի մշակումը, categorical encoding-ը,
ըստ անհրաժեշտության artist references-ի ավելացումը և խառնված global batch-երի կազմումը։
`dataset.py`-ը կարդում է ստացված ֆայլերը և ստուգում յուրաքանչյուր checksum-ը՝ train և validation
arrays-ը բեռնելուց առաջ։ Test մասի checksum-ը ևս ստուգվում է test evaluation-ն անջատված լինելու դեպքում,
իսկ այդ arrays-ը բեռնվում են միայն `--evaluate-test`-ով։ Բեռնման և prediction-ի ժամանակ
կիրառվում են արդեն պահպանված fitting-ի արդյունքները։

`model.py`-ը կառուցում է սկզբնական network-ը՝
`features → Linear(width) → ReLU → Linear(width) → ReLU → Linear(1)`։
Training target-ը `log1p(price)` կամ `sqrt(price) / 10` է։ float32-ի cast-ը կատարվում է
սկզբնական հաշվարկի նույն տեղում։ Prediction-ը float64-ով վերադարձվում է գնի սկզբնական սանդղակին՝
`max(expm1(output), 0)` կամ `max(output, 0)² × 100` բանաձևով։ Երկրորդ բանաձևում clamp-ը
կատարվում է քառակուսի բարձրացնելուց առաջ, ուստի network-ի բացասական ելքը տալիս է զրո գին։
Fitting-ի ընթացքում գնի վերին սահման չի հաշվարկվում։

`training.py`-ը կատարում է ուսուցումը epoch-ներով՝ AdamW-ի և փոխակերպված targets-ի mean MSE-ի միջոցով։
Մեկ epoch-ը պահպանված ամբողջական global batch-երով մեկ անցում է։ Դրանից հետո `evaluation.py`-ը
հաշվում է validation սխալը՝ գնի սկզբնական միավորներով։ Ամեն անգամ, երբ validation RMSE-ն փոքրանում է,
պահպանվում են weights-ի պատճենները։ Վերջին epoch-ից հետո բեռնվում են լավագույն weights-ը։
Հավասար արդյունքի դեպքում պահվում է ավելի վաղ checkpoint-ը։ Եթե պահանջվել են test metrics,
դրանք հաշվվում են այս ընտրությունից հետո։ Weights-ի ընտրությունը կատարվում է validation RMSE-ով։

`evaluation.py`-ը գումարում է absolute errors-ը, squared errors-ը և օրինակների քանակը։
Այն հաշվում է `MAE = sum(abs(error)) / count` և
`RMSE = sqrt(sum(error²) / count)`։ Մի քանի worker-ի դեպքում այս գումարները նախ համատեղվում են,
ապա կատարվում է բաժանումը։ Տարբեր չափի բաժինների դեպքում յուրաքանչյուր worker-ի RMSE-ների
միջինացումը սխալ արդյունք կտար։

`distributed.py`-ում յուրաքանչյուր worker ունի **rank**՝ զրոյից սկսվող ամբողջ թիվ։
**World size**-ը workers-ի ընդհանուր քանակն է։ 128 չափի global batch-ի և երկու worker-ի դեպքում
յուրաքանչյուր worker մեկ քայլում մշակում է 64 տարբեր օրինակ։ DDP-ն միջինացնում է դրանց gradients-ը։
Հավասար local batch-երը պահպանում են global mean loss-ի հաշվարկը։ Batching-ի ալգորիթմը
յուրաքանչյուր world size-ի դեպքում բաց է թողնում նույն վերջին ոչ ամբողջական global batch-ը։
Ուսուցման օրինակները մշակում է առանց լրացուցիչ padding-ի։

Evaluation-ի ժամանակ rank 0-ը մշակում է `0, world_size, 2*world_size, ...` indices-ը,
rank 1-ը սկսում է index 1-ից, և նույն սկզբունքով աշխատում են մյուս ranks-ը։ Յուրաքանչյուր օրինակ
հաշվվում է մեկ անգամ, նաև երբ օրինակների քանակը չի բաժանվում world size-ի վրա։ Evaluation-ը
կատարվում է անմիջապես network-ով, քանի որ workers-ը կարող են ունենալ տարբեր քանակով evaluation batches։
CPU time-ը և peak process memory-ն հավաքվում են բոլոր ranks-ից։ Մեքենաների քանակը որոշվում է
hostnames-ով՝ workers-ի քանակից առանձին։

`artifacts.py`-ի միջոցով rank zero-ն պահպանում է հետևյալ վեց ֆայլերը։

- `model.pt`-ում պահվում են ընտրված state dictionary-ն, input size-ը, width-ը,
  target transform-ը և dataset checksum-ը։
- `features.json`-ը և `manifest.json`-ը dataset artifacts-ի ճշգրիտ պատճեններն են՝ նույն bytes-ով։
- `history.json`-ում պահվում են յուրաքանչյուր epoch-ի validation MAE/RMSE-ն։
- `run.json`-ում պահվում են configuration-ը, ընտրված metrics-ը, ժամանակները, ռեսուրսների չափումները,
  versions-ը, Azure job-ի նույնացուցիչը և Git commit-ը։
- `pip-freeze.txt`-ում պահվում են տեղադրված packages-ի versions-ը։

MLflow-ում պահպանվել են parameters-ի և metrics-ի սկզբնական անունները, գրանցման steps-ը և
`coursework` artifact պանակը։ Run-ը սկսում, դրա տվյալները գրանցում և ավարտում է միայն rank zero-ն։
Արդեն ակտիվ Azure ML run-ի դեպքում օգտագործվում է այդ run-ը։ Offline աշխատանքի համար կիրառվում է
`--no-mlflow` տարբերակը։

`predict.py`-ը CPU-ի վրա բեռնում է վստահելի checkpoint-ը և օգտագործում դրա պահպանված feature
configuration-ը։ Այն ստուգում է CSV-ի columns-ը և rows-ի կառուցվածքը, կիրառում encoder-ը,
ելքերը վերածում գների և մուտքի հերթականությամբ գրում `artwork_id,predicted_price` արդյունքը։
Գները պետք է լինեն finite և nonnegative։ Artwork identifier-ի բացակայության կամ դատարկ արժեքի դեպքում
օգտագործվում է տողի համարը՝ զրոյից սկսվող հաշվարկով։ Դատարկ numeric cells-ի համար կիրառվում են
պահպանված imputation կանոնները։

### Համատեղելիությունը և սխալների մշակման փոփոխությունները

Պահպանվել են training/prediction flags-ը և դրանց defaults-ը։
`model_for`, `training_target`, `price_from_output`, `evaluate`, `barrier` և
`reduce_max` ֆունկցիաները հնարավոր է import անել `src.train`-ից։ Նոր կոդում դրանք կարելի է
import անել իրենց modules-ից։ Պահպանվել են Sequential layers-ի indices-ը և checkpoint dictionary-ի keys-ը։
Եթե checkpoint-ում բացակայում է `target_transform`-ը, որպես default կիրառվում է `log1p`-ը։

Հետևյալ փոփոխություններով բարելավվել է սխալների մշակումը և invalid inputs-ը ավելի վաղ են հայտնաբերվում։
Valid փորձերի թվային հաշվարկները պահպանվել են։

- Նախկինում rank-zero-ի output/MLflow exception-ը կարող էր մյուս ranks-ին թողնել collective-ի
  սպասման մեջ։ Այժմ workers-ը փոխանակում են սխալների նկարագրությունները local loading-ից,
  output setup-ից, evaluation-ից, epoch logging-ից, checkpoint-ի վերականգնումից և պահպանումից հետո։
  Բոլոր workers-ը այդ փոխանակումները կատարում են նույն հերթականությամբ։
- Process groups-ը փակվում են ինչպես հաջող ավարտի, այնպես էլ failure-ի դեպքում։ Cleanup-ի ժամանակ
  օգտագործվում է առանց barrier-ի փակում, որպեսզի արդեն ձախողված worker-ի սպասում չառաջանա։
  Հնարավորության դեպքում MLflow runs-ը փակվում են failed կարգավիճակով։ Cleanup-ի սխալի դեպքում
  պահպանվում է սկզբնական սխալի տեղեկությունը։
- NaN/infinite hyperparameters-ի, manifest checksums-ի բացակայության, սխալ arrays-ի,
  count/features-ի անհամապատասխանության, սխալ CSV rows-ի, անհամատեղելի feature encoders-ի և
  prediction-ի քանակի անհամապատասխանության դեպքում ստացվում են հստակ validation errors։
- Training-ի կրկնվող կանչերում interop threads-ի քանակը պահվում է մեկ՝ արդեն կարգավորված
  PyTorch thread pool-ը կրկին կարգավորելու փորձից խուսափելով։

DDP constructor-ի կամ forward/backward collective-ի սխալի, process-ի կանգի և network failure-ի
դեպքերում գործում են Gloo-ի տասը րոպեանոց timeout-ը և launcher-ի վերահսկումը։ Սխալների local
փոխանակումը բավարար չէ բացակայող worker-ը վերականգնելու համար։ Բոլոր workers-ը պետք է օգտագործեն
նույն CLI configuration-ը և dataset-ը։ Համաժամեցումը լրացուցիչ ժամանակ է պահանջում, ուստի
կատարման ժամանակները կարող են տարբերվել refactoring-ից առաջվա չափումներից։

Git metadata-ում գրանցվում է HEAD-ը կամ `COURSEWORK_GIT_COMMIT`-ը։ Commit չարված source փոփոխությունները
ճշտելու համար միայն այդ գրառումը բավարար չէ։ Peak RSS-ի համար կիրառվում են Linux-ի
`resource.getrusage`-ի սկզբնական միավորները, և չափվում է process-ի օգտագործած հիշողությունը։

### Refactoring-ից հետո pipeline-ի գործարկումն ու ստուգումը

Յուրաքանչյուր training run-ի համար օգտագործել **նոր output directory**։ Պատրաստված v4 dataset-ի հրամաններն են։

```bash
python -m src.train --data data/prepared/artworks-v4 --output runs/refactored-example --epochs 40 --global-batch 128 --width 64 --learning-rate 0.001 --weight-decay 0.0001 --threads 2 --seed 42 --target-transform sqrt --evaluate-test --no-mlflow
python -m src.predict --model-dir runs/refactored-example --input examples/artworks.csv --output /tmp/refactored-predictions.csv
```

Նույն ուսուցումը երկու local CPU worker-ով գործարկելու հրամանն է։

```bash
python -m torch.distributed.run --standalone --nproc_per_node=2 -m src.train --data data/prepared/artworks-v4 --output runs/refactored-ddp-example --epochs 40 --global-batch 128 --width 64 --learning-rate 0.001 --weight-decay 0.0001 --threads 2 --seed 42 --target-transform sqrt --evaluate-test --no-mlflow
```

Tracking-ը միացնելու համար հրամանից հեռացնել `--no-mlflow`-ը։ Azure ML YAML ֆայլերը համատեղելի են
refactoring-ից հետո ստացված կոդի հետ։ `python -m src.train` հրամանը, Gloo backend-ը,
environment variables-ը, parameters-ը և artifacts-ը պահպանում են իրենց աշխատանքը,
իսկ `code: ../../`-ը ներառում է բոլոր նոր source modules-ը։ `azure/data.yaml`-ը հղվում է local
`artworks-v2` տվյալներին։ Այս checkout-ում առկա են v3/v4 տարբերակները։ Այդ data asset-ը local
միջավայրում կրկին ստեղծելու համար նախ պետք է պատրաստել v2-ը՝ վերևում բերված հրահանգներով։
Azure-ում գրանցված dataset-ը և փորձի configuration-ը պահպանվել են։

```bash
python -m compileall -q src tests tools
python -m unittest discover -s tests -v
```

Tests-ը ներառում են երկու transforms-ը, checkpoint-ի և legacy ձևաչափի բեռնումը, prediction CSV-ի
արժեքները, dataset integrity-ն, մեկ process-ով ուսուցումը և local MLflow tracking-ը՝ այն տեղադրված լինելու դեպքում։
Երկու իրական worker-ով tests-ը ստուգում են երկու transforms-ը և մեկ rank-ի failure-ը՝ loading-ի,
output setup-ի, evaluation-ի, epoch logging-ի և artifacts-ի պահպանման փուլերում։ Եթե Gloo-ն կամ local
sockets-ը հասանելի չեն, այդ tests-ը բաց են թողնվում՝ skip կարգավիճակով։ Mocked collectives-ով
distributed unit tests-ը ստուգում են այդ մոդելավորված դեպքերը, իսկ իրական DDP-ի աշխատանքը գնահատվում է
երկու worker-ով գործարկումներով։

Refactoring-ի ընթացքում նույն synthetic fixture-ով սկզբնական և նոր single-process գործարկումները
երկու transforms-ի համար տվել են ճշգրիտ համընկնող արդյունքներ։ Իրական v4 տվյալներով 40-epoch sqrt
գործարկման դեպքում ևս համընկել են յուրաքանչյուր checkpoint tensor-ը, validation history-ի բոլոր
գրառումները, ընտրված epoch-ը՝ 29, և վերջնական metrics-ը՝ MAE 94.91816236190864 ու
RMSE 242.33510576982383՝ 6,236 test գրառմամբ։ Համընկել են նաև երկու պահպանված մոդելների
օրինակային predictions-ը։ Ժամանակավոր համեմատության outputs-ը պահվել են `/tmp`-ում։
Ստուգումների ժամանակ պահպանվել են արդեն եղած datasets-ը, փորձերի outputs-ը և presentation ֆայլերը։
Իրական test արդյունքներն ու միջավայրի սահմանափակումները գրանցված են
[validation-ի հաշվետվությունում](reports/refactoring-validation.json)։ Այս refactoring-ի ստուգումները
կատարվել են local միջավայրում։

Հետագայում, push-ից առաջ, local sockets թույլատրող միջավայրում հաջող անցել են բոլոր 42 tests-ը՝
առանց skip-ի։ Դրանք ներառել են երկու target transforms-ով իրական two-process Gloo ուսուցումը և
համակարգված failures-ը dataset-ի բեռնման, output setup-ի, evaluation-ի, epoch logging-ի և artifacts-ի
պահպանման փուլերում։ Յուրաքանչյուր արհեստականորեն առաջացրած failure-ի դեպքում երկու workers-ը
հաստատել են process group-ի cleanup-ը։ Այս արդյունքները վերաբերում են local two-process
գործարկումներին։ Refactoring-ից հետո Azure multi-node գործարկման ստուգումը մնում է առանձին քայլ։
