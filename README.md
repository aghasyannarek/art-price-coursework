# Արվեստի գործերի գների կանխատեսում Azure-ում

Նարեկ Աղասյանի կուրսային նախագիծ

Նախագծի նպատակն է աճուրդային տվյալներով կանխատեսել արվեստի գործի գինը և ուսումնասիրել նույն նեյրոնային ցանցի ուսուցումը մեկ ու երկու Azure մեքենայով։ Ծրագիրը ներառում է տվյալների մաքրումը, հատկանիշների պատրաստումը, մոդելի ուսուցումը և գնի կանխատեսումը։

## Փաստաթղթեր

- [Կուրսային աշխատանքի տեքստ](COURSEWORK.md)
- [Ներկայացման սլայդներ](presentation/coursework-hy.pptx)
- [Աղբյուրներ](REFERENCES.md)
- [Տվյալների պատրաստման արդյունքներ](reports/data-review.md)
- [Կանխատեսման բարելավման փորձերը](reports/model-improvement.md)

## Ծրագրի կառուցվածքը

| Պանակ | Նպատակ |
|---|---|
| `src/data.py` | Տվյալների բաժանում և հատկանիշների թվային ներկայացում |
| `src/train.py` | Ցանցի կառուցում, ուսուցում, DDP և գնահատում |
| `src/predict.py` | Պահպանված մոդելով նոր գնի կանխատեսում |
| `tools/` | Տվյալների ներբեռնում, մաքրում և ստուգում |
| `azure/` | Հաշվարկային մեքենաների, միջավայրի և փորձերի կարգավորումներ |
| `tests/` | Ծրագրային ստուգումներ |
| `reports/` | Տվյալների պատրաստման պահպանված արդյունքներ |

## Տեղային գործարկում

Պահանջվում է Linux միջավայր և Python։ Տեղադրման ծրագիրը պատրաստում է Python 3.11.14 միջավայրն ու անհրաժեշտ գրադարանները։

```bash
bash tools/setup_local.sh
source .venv/bin/activate
```

Տվյալների սկզբնաղբյուրը RepOD-ն է, լիցենզիան՝ ODbL 1.0։ Մաքուր տեղային պատճենում տվյալները պատրաստելու համար կիրառվում են հետևյալ հրամանները։

```bash
python tools/download_data.py
python tools/normalize_repod.py
python tools/prepare.py --input data/raw/artworks-v2.csv --output data/prepared/artworks-v2 --currency EUR --seed 42 --kind real
python -m tools.check_prepared
```

Ստացված հավաքածուն ունի 42,246 գրառում և 410 մուտքային հատկանիշ։ Ուսուցման մասում կա 29,755, ստուգման մասում՝ 6,255, փորձարկման մասում՝ 6,236 գրառում։ Փոխակերպման կանոնները հաշվարկվում են ուսուցման մասից։

Ելակետային մոդելի տեղային ուսուցումը

```bash
python -m src.train --data data/prepared/artworks-v2 --output runs/baseline --epochs 30 --global-batch 128 --width 128 --learning-rate 0.001 --weight-decay 0.0001 --threads 2 --no-mlflow
```

Նոր ուսուցման համար ընտրել նոր ելքային պանակ։ Պահպանված մոդելով նոր կանխատեսում կատարելու հրամանը

```bash
python -m src.predict --model-dir runs/baseline --input examples/artworks.csv --output /tmp/artwork-predictions.csv
```

Մուտքային օրինակը պարունակում է ստեղծման տարին, մակերեսը, հեղինակը, տեխնիկան, ստորագրության տվյալն ու վիճակը։ Մակերեսի միավորը սմ² է, կանխատեսման միավորը՝ EUR։ Օրինակը կազմված է հաշվարկը ցուցադրելու համար։

### Բարելավված մոդելը

Տեղային փորձերում ավելացվել են հեղինակի ուսուցման մասի վաճառքների միջին գնի և քանակի երկու հատկանիշներ։ Գնի ուսուցման թիրախը փոխակերպվել է քառակուսի արմատով։ Նոր մուտքն ունի 412 արժեք, իսկ ցանցի երկու թաքնված շերտերը՝ 64-ական միավոր։ 6,236 փորձարկման գրառումներում MAE-ն նվազել է 101.08-ից մինչև 94.92 EUR, RMSE-ն՝ 251.45-ից մինչև 242.34 EUR։ [Փորձերի պայմաններն ու սահմանափակումները](reports/model-improvement.md)

Տվյալների նոր տարբերակի և մոդելի պատրաստումը

```bash
python tools/prepare.py --input data/raw/artworks-v2.csv --output data/prepared/artworks-v4 --currency EUR --seed 42 --kind real --artist-prior 5
python -m tools.check_prepared --prepared data/prepared/artworks-v4 --output /tmp/preparation-checks-v4.json
python -m src.train --data data/prepared/artworks-v4 --output runs/artist-reference-model --epochs 40 --global-batch 128 --width 64 --learning-rate 0.001 --weight-decay 0.0001 --threads 2 --seed 42 --target-transform sqrt --evaluate-test --no-mlflow
python -m src.predict --model-dir runs/artist-reference-model --input examples/artworks.csv --output /tmp/artwork-predictions-v4.csv
```

Տեղային համեմատության ֆայլը `runs/predictions/model-comparison.csv` է։ Այն պարունակում է իրական գինը, նախորդ և նոր կանխատեսումները, ինչպես նաև երկու սխալները։ Տեղային գործարկումների պանակում պահվում են նաև մոդելի ֆայլերն ու ուսուցման չափումները։

## Azure-ի գործարկում

Azure-ի գործողությունները կատարվում են պաշտոնական CLI հրամաններով։ Պահանջվում է ակտիվ բաժանորդագրություն և տեղադրված `ml` ընդլայնում։ Հրամանները ստեղծում ու օգտագործում են վճարովի ամպային ռեսուրսներ։

Ստորև բերված Azure կարգավորումները վերաբերում են 410 մուտքով ելակետային փորձերին։ 412 մուտքով բարելավման փորձերը կատարվել են տեղային համակարգչով։

### Միջավայրի պատրաստում

Նոր միջավայրում պետք է պատրաստել `rg-art-coursework` ռեսուրսների խումբը և `ml-art-coursework` աշխատանքային միջավայրը։ Նախապես Azure Portal-ում ստուգել North Europe-ի հասանելիությունը և երկու `Standard_DS2_v2` մեքենայի համար անհրաժեշտ առնվազն չորս ազատ պրոցեսորային միջուկի սահմանը։

```bash
az login
az extension add --name ml
az group create --name rg-art-coursework --location northeurope
az ml workspace create --file azure/workspace.yaml -g rg-art-coursework
az ml compute create --file azure/compute.yaml -g rg-art-coursework -w ml-art-coursework
az ml environment create --file azure/environment.yaml -g rg-art-coursework -w ml-art-coursework
az ml data create --file azure/data.yaml -g rg-art-coursework -w ml-art-coursework
```

Այս հրամանները նախատեսված են նոր ռեսուրսների պատրաստման համար։ Արդեն կարգավորված միջավայրում օգտագործվում են ուսուցման գործարկման հրամանները։ Հաշվարկային խմբի սահմաններն են 0–2 հանգույց։

### Ուսուցման գործարկում

Կոդի փոփոխությունները պահել Git commit-ով, այնուհետև կատարել նախնական երկու շրջանով ուսուցումը։ `--set` դաշտում փոխանցվում է գործարկվող կոդի տարբերակը։

```bash
az ml job create --file azure/jobs/smoke.yaml -g rg-art-coursework -w ml-art-coursework --set environment_variables.COURSEWORK_GIT_COMMIT="$(git rev-parse HEAD)" --stream
```

Մեկ մեքենայի համար `--file`-ում ընտրել `azure/jobs/baseline.yaml`, երկու մեքենայի համար՝ `azure/jobs/ddp.yaml`։ Կրկնությունների համար նույն հրամանին ավելացնել `inputs.seed=42`, `inputs.seed=43` կամ `inputs.seed=44`՝ `--set`-ի հաջորդ արժեքով։

Պարամետրերի որոնումը գործարկվում է առանձին հրամանով։

```bash
az ml job create --file azure/jobs/sweep.yaml -g rg-art-coursework -w ml-art-coursework --set trial.environment_variables.COURSEWORK_GIT_COMMIT="$(git rev-parse HEAD)" --stream
```

Գործարկման կարգավորումները, չափումները և մոդելի ֆայլերը հասանելի են Azure Machine Learning Studio-ի Jobs բաժնում։ Ավարտված գործարկման կարգավիճակը կարելի է ստուգել նաև CLI-ով։ `JOB_NAME`-ի տեղում գրել գործարկման իրական անունը։

```bash
az ml job show --name JOB_NAME -g rg-art-coursework -w ml-art-coursework --query status -o tsv
```

## Ծրագրային ստուգումներ

```bash
python -m unittest discover -s tests -v
```

Ստուգումները ներառում են տվյալների մաքրումը, բաժանումը, հատկանիշների պատրաստումը և ուսուցման աշխատանքը։
