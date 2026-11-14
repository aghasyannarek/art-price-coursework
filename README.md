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
| `src/train.py` | Ցանցի կառուցում, ուսուցում, DDP և գնահատում |
| `src/predict.py` | Պահպանված մոդելով նոր գնի կանխատեսում |
| `tools/` | Տվյալների ներբեռնում, մաքրում և ստուգում |
| `azure/` | Հաշվարկային մեքենաների, միջավայրի և փորձերի կարգավորումներ |
| `tests/` | Ծրագրային ստուգումներ |
| `reports/` | Տվյալների ստուգումներ և մոդելի գնահատման արդյունքներ |
| `presentation/` | Ներկայացման սլայդներ և դրանց թվային հիմքը |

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
