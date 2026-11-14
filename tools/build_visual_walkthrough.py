"""Build coursework figures from saved model weights and recorded Azure timings."""
import argparse
import csv
import hashlib
import json
import statistics
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, MaxNLocator
import numpy as np
import torch

from src.data import digest, transform
from src.train import model_for, price_from_output

ROOT = Path(__file__).resolve().parents[1]
BLUE = '#29558C'
ORANGE = '#B97124'
DARK = '#202B38'
GREY = '#657383'


def read_csv(path):
    with path.open(newline='', encoding='utf-8-sig') as stream:
        return list(csv.DictReader(stream))


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False)+'\n', encoding='utf-8')


def style_axis(ax, axis='y'):
    ax.spines[['top', 'right']].set_visible(False)
    ax.grid(axis=axis, color='#DCE2E9', linewidth=.7)
    ax.set_axisbelow(True)


def finish(fig, path, note):
    fig.text(.075, .035, note, fontsize=10, color=GREY, va='bottom')
    fig.savefig(path, dpi=180, facecolor='white', metadata={'Author': 'Նարեկ Աղասյան'})
    plt.close(fig)


def build(root=ROOT, scaling_path=None):
    out = root / 'presentation/charts'
    out.mkdir(parents=True, exist_ok=True)
    data = root / 'data/prepared/artworks-v4'
    model_dir = root / 'runs/artist-reference-model'
    selected = json.loads((model_dir / 'selection.json').read_text())
    recorded = json.loads((root / 'reports/model-improvement.json').read_text())
    manifest = json.loads((data / 'manifest.json').read_text())
    assert digest(model_dir / 'model.pt') == selected['model_sha256']
    assert digest(data / 'manifest.json') == selected['dataset_sha256']
    assert digest(data / 'test.npz') == manifest['files']['test.npz']
    assert digest(model_dir / 'features.json') == digest(data / 'features.json')
    c = torch.load(model_dir / 'model.pt', map_location='cpu', weights_only=True)
    assert c['dataset_sha256'] == selected['dataset_sha256']
    assert c['target_transform'] == 'sqrt'
    torch.set_num_threads(2)
    net = model_for(c['input_features'], c['width'])
    net.load_state_dict(c['state_dict']); net.eval()
    with np.load(data / 'test.npz', allow_pickle=False) as archive:
        x, actual = archive['x'], archive['y']
    with torch.no_grad():
        predicted = np.concatenate([price_from_output(net(torch.from_numpy(x[i:i+1024])).squeeze(1), c['target_transform']).numpy()
                                    for i in range(0, len(x), 1024)])
    inputs = read_csv(root / 'runs/predictions/test-input.csv')
    old_csv = read_csv(root / 'runs/predictions/test-values.csv')
    saved_csv = read_csv(root / 'runs/predictions/artist-reference-test-values.csv')
    comparisons = read_csv(root / 'runs/predictions/model-comparison.csv')
    assert len(inputs) == len(old_csv) == len(comparisons) == len(actual) == 6236
    ids = [r['artwork_id'] for r in inputs]
    assert ids == [r['artwork_id'] for r in old_csv] == [r['artwork_id'] for r in saved_csv]
    assert ids == json.loads((data / 'splits.json').read_text())['test']
    encoder = json.loads((model_dir / 'features.json').read_text())
    np.testing.assert_allclose(transform(inputs, encoder), x, rtol=1e-6, atol=1e-6)
    original = np.array([float(r['predicted_price']) for r in old_csv])
    np.testing.assert_allclose(predicted, [float(r['predicted_price']) for r in saved_csv], rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(actual, [float(r['actual_price_eur']) for r in comparisons], atol=.005, rtol=0)
    np.testing.assert_allclose(predicted, [float(r['improved_predicted_price_eur']) for r in comparisons], atol=.005, rtol=0)
    error = np.abs(predicted - actual)
    old_error = original - actual
    metrics = {'count': len(actual), 'mae_eur': float(error.mean()),
               'rmse_eur': float(np.sqrt(np.mean((predicted-actual)**2))),
               'median_absolute_error_eur': float(np.median(error)),
               'within_50_eur_percent': float(100*np.mean(error <= 50)),
               'within_100_eur_percent': float(100*np.mean(error <= 100)),
               'original_mae_eur': float(np.abs(old_error).mean()),
               'original_rmse_eur': float(np.sqrt(np.mean(old_error**2)))}
    for field, key in [('mae_eur', 'mae'), ('rmse_eur', 'rmse')]:
        np.testing.assert_allclose(metrics[field], recorded['final_test_comparison']['improved'][key], rtol=1e-6)
    assert np.isfinite(predicted).all() and (predicted >= 0).all()
    plt.rcParams.update({'font.family': ['Noto Sans Armenian', 'Noto Sans', 'DejaVu Sans'],
                         'font.size': 12, 'axes.titlesize': 16, 'axes.labelsize': 13,
                         'text.color': DARK, 'axes.labelcolor': DARK, 'axes.edgecolor': GREY,
                         'xtick.color': DARK, 'ytick.color': DARK, 'figure.facecolor': 'white'})
    euro = FuncFormatter(lambda value, _: f'{value:,.0f}')
    common_note = 'Տեղային բարելավված մոդել · 6,236 փորձարկման գրառում · նույն փորձարկման տվյալներով հետազոտական համեմատություն'

    # 1. Full-range scatter and an explicitly labelled zoom; no sampled points.
    fig, axes = plt.subplots(1, 2, figsize=(12.8, 7.2), gridspec_kw={'wspace': .27})
    fig.suptitle('Վաճառքի գինը և մոդելի կանխատեսումը', x=.075, ha='left', fontsize=23, y=.95)
    fig.text(.075, .855, 'Յուրաքանչյուր կետը մեկ աճուրդային գրառում է։ Կտրտված գիծը ճշգրիտ կանխատեսումն է։', fontsize=12, color=GREY)
    bound = float(np.ceil(max(actual.max(), predicted.max()) / 1000) * 1000)
    inside = int(np.sum((actual <= 1000) & (predicted <= 1000)))
    for ax, top, label in zip(axes, [bound, 1000], ['Ամբողջ գնային միջակայքը', 'Խոշորացում՝ մինչև 1,000 EUR']):
        ax.scatter(actual, predicted, color=BLUE, alpha=.22, s=11, linewidth=0, rasterized=True)
        ax.plot([0, top], [0, top], '--', color=DARK, linewidth=1.2)
        ax.set(xlim=(0, top), ylim=(0, top), xlabel='Վաճառքի գին, EUR', ylabel='Կանխատեսված գին, EUR', title=label)
        ax.xaxis.set_major_formatter(euro); ax.yaxis.set_major_formatter(euro)
        style_axis(ax, 'both')
    fig.subplots_adjust(left=.075, right=.97, top=.76, bottom=.22)
    finish(fig, out / '01-actual-vs-predicted.png',
           f'{common_note}\nԱջ պատուհանում՝ {inside:,} կետ․ մնացած {len(actual)-inside} կետը տեսանելի է ձախ գծապատկերում։')

    # 2. Illustrative cases: deterministic selection, including an improvement and a failure.
    eligible = np.flatnonzero((actual >= 60) & (actual <= 150) & (error <= 5))
    close = int(eligible[np.argmin(np.abs(actual[eligible] - np.median(actual)))])
    eligible = np.flatnonzero((actual >= 100) & (actual <= 300))
    typical = int(eligible[np.argmin(np.abs(error[eligible] - np.median(error)))])
    lot_index = {r['lot_id']: i for i, r in enumerate(comparisons)}
    chosen = [(close, 'Մոտ կանխատեսում', 'near_median_price_and_error_at_most_5'),
              (typical, 'Մեդիանին մոտ բացարձակ սխալ', 'nearest_median_error_with_price_100_to_300'),
              (lot_index['59795855'], 'Թանկ գործի օրինակ', 'illustrative_named_lot_59795855'),
              (lot_index['60478763'], 'Մեծ սխալի օրինակ', 'illustrative_named_lot_60478763')]
    fig, axes = plt.subplots(2, 2, figsize=(12.8, 7.2))
    fig.suptitle('Առանձին գործերի գնի կանխատեսումներ', x=.075, ha='left', fontsize=22, y=.96)
    examples = []
    for ax, (idx, title, rule) in zip(axes.flat, chosen):
        a, p = float(actual[idx]), float(predicted[idx])
        bars = ax.barh([1, 0], [a, p], color=[GREY, BLUE], height=.55)
        bars[1].set_hatch('//')
        ax.set_yticks([1, 0], ['Վաճառք', 'Մոդել'])
        ax.set_xlim(0, max(a, p)*1.36)
        ax.set_ylim(-.65, 1.65)
        for y, value in zip([1, 0], [a, p]):
            ax.text(value + max(a, p)*.035, y, f'€{value:,.2f}', va='center', fontsize=12, weight='bold')
        ax.set_title(f'{title}\n{inputs[idx]["artist"]} · գրառում {comparisons[idx]["lot_id"]}', loc='left', fontsize=12, pad=10)
        ax.text(.02, -.38, f'Բացարձակ սխալ՝ €{abs(p-a):,.2f}', transform=ax.transAxes, fontsize=11, color=ORANGE)
        ax.xaxis.set_major_formatter(euro)
        ax.xaxis.set_major_locator(MaxNLocator(nbins=4))
        style_axis(ax, 'x')
        examples.append({'lot_id': comparisons[idx]['lot_id'], 'artwork_id': ids[idx],
                         'inputs': inputs[idx], 'actual_eur': a, 'predicted_eur': p,
                         'original_prediction_eur': float(original[idx]), 'absolute_error_eur': abs(p-a),
                         'display_role': title, 'selection_rule': rule})
    fig.subplots_adjust(left=.115, right=.97, top=.80, bottom=.24, wspace=.35, hspace=1.18)
    finish(fig, out / '02-example-predictions.png',
           'Ցուցադրական օրինակներ, ոչ պատահական ընտրանք։ Յուրաքանչյուր վահանակն ունի իր սանդղակը։\nՕրինակները վերցրել եմ 6,236 գրառում պարունակող փորձարկման հավաքածուից։')

    # 3. Disjoint, labelled error bands; bar heights are shares, not histogram density.
    edges = [0, 25, 50, 100, 250, 500, np.inf]
    counts, _ = np.histogram(error, bins=edges)
    assert counts.sum() == len(error)
    shares = counts / len(error) * 100
    labels = ['0–<25', '25–<50', '50–<100', '100–<250', '250–<500', '500 և ավելի']
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    fig.suptitle('Որքա՞ն է սխալվում մոդելը', x=.075, ha='left', fontsize=23, y=.95)
    fig.text(.075, .85, f'Մեդիան սխալ՝ €{np.median(error):.2f}     |     Միջին բացարձակ սխալ՝ €{error.mean():.2f}', fontsize=15)
    bars = ax.bar(labels, shares, width=.62, color=BLUE, edgecolor=DARK, linewidth=.5)
    bars[-1].set_color(ORANGE); bars[-1].set_hatch('//')
    for bar, share, count in zip(bars, shares, counts):
        ax.text(bar.get_x()+bar.get_width()/2, share+.8, f'{share:.1f}%\n{count:,} գրառում', ha='center', fontsize=12)
    ax.set(ylim=(0, max(shares)*1.32), ylabel='Փորձարկման գրառումների բաժինը, %', xlabel='Բացարձակ սխալի միջակայքը, EUR')
    style_axis(ax)
    fig.subplots_adjust(left=.09, right=.97, top=.76, bottom=.23)
    finish(fig, out / '03-error-distribution.png',
           f'{common_note}\nՍյուները ցույց են տալիս տարբեր չափի բացարձակ սխալներով գրառումների բաժինները։')

    # 4. Same test records, original versus improved; no unmeasured uncertainty bars.
    fig, ax = plt.subplots(figsize=(12.8, 7.2))
    fig.suptitle('Նախորդ և բարելավված մոդելների համեմատությունը', x=.075, ha='left', fontsize=22, y=.95)
    pos = np.arange(2)
    original_values = [metrics['original_mae_eur'], metrics['original_rmse_eur']]
    improved_values = [metrics['mae_eur'], metrics['rmse_eur']]
    for offset, values, color, label, hatch in [(-.17, original_values, GREY, 'Նախորդ մոդել', None),
                                              (.17, improved_values, BLUE, 'Բարելավված մոդել', '//')]:
        bars = ax.bar(pos+offset, values, width=.30, color=color, label=label, hatch=hatch)
        for bar, value in zip(bars, values):
            ax.text(bar.get_x()+bar.get_width()/2, value+6, f'€{value:.2f}', ha='center', fontsize=16)
    ax.set_xticks(pos, ['MAE · միջին բացարձակ սխալ', 'RMSE · մեծ սխալներին զգայուն չափանիշ'])
    ax.set(ylabel='Գնի կանխատեսման սխալ, EUR', ylim=(0, 330))
    ax.legend(frameon=False, loc='upper left', fontsize=13); style_axis(ax)
    fig.subplots_adjust(left=.09, right=.97, top=.82, bottom=.24)
    finish(fig, out / '04-model-comparison.png',
           'Երկու մոդելը համեմատել եմ նույն 6,236 փորձարկման գրառումներով։ Բարելավումը կատարել եմ տեղային CPU-ով։\nՀետազոտական գնահատում՝ նախորդ փորձարկման արդյունքներն ուսումնասիրելուց հետո։')

    # 5. Separate controlled Azure experiment: recompute mean/sample SD from six raw runs.
    if scaling_path is not None:
        scaling = json.loads(Path(scaling_path).read_text())
        runs = scaling['runs']
        assert {r['nodes'] for r in runs} == {1, 2}
        values = [[r['train_seconds'] for r in runs if r['nodes'] == n] for n in (1, 2)]
        assert all(len(v) == 3 for v in values)
        means = [statistics.mean(v) for v in values]; sd = [statistics.stdev(v) for v in values]
        speedup = means[0] / means[1]
        fig, ax = plt.subplots(figsize=(12.8, 7.2))
        fig.suptitle('Մեկ և երկու Azure մեքենայով ուսուցումը', x=.075, ha='left', fontsize=23, y=.95)
        fig.text(.075, .85, f'Այս փոքր մոդելը երկու մեքենայով {means[1]/means[0]:.2f} անգամ ավելի երկար է ուսուցանվել։', fontsize=14)
        bars = ax.bar([0, 1], means, yerr=sd, capsize=8, color=[BLUE, ORANGE], width=.50)
        bars[1].set_hatch('//')
        for i, observations in enumerate(values):
            ax.scatter(np.linspace(i-.05, i+.05, 3), observations, color=DARK, zorder=4, s=25)
            ax.text(i, means[i]+sd[i]+3, f'{means[i]:.2f} ± {sd[i]:.2f} վրկ', ha='center', fontsize=16)
        ax.set_xticks([0, 1], ['1 մեքենա', '2 մեքենա · DDP'])
        ax.set(ylabel='Ուսուցման հաշվարկային ժամանակ, վրկ', ylim=(0, 88)); style_axis(ax)
        fig.subplots_adjust(left=.09, right=.97, top=.76, bottom=.23)
        finish(fig, out / '05-azure-training-time.png',
               'Ելակետային 410 մուտքով Azure մոդել · 30 շրջան · 3 զույգ կրկնություն\nՄիջին ± ընտրանքային ստանդարտ շեղում։ Մեկնարկը, հերթն ու ֆայլերի փոխանցումը ներառված չեն։')
        write_json(out / 'azure-scaling-source.json', scaling)
    else:
        speedup = None
    result = {'author': 'Նարեկ Աղասյան', 'metrics': metrics, 'examples': examples, 'checkpoint_sha256': selected['model_sha256'],
              'dataset_manifest_sha256': selected['dataset_sha256'], 'checkpoint_target_transform': c['target_transform'],
              'full_precision_predictions_recomputed': True, 'all_test_inputs_match_prepared_tensors': True,
              'scatter_zoom_visible_points': inside, 'scatter_zoom_outside_points': len(actual)-inside,
              'error_band_edges_eur': [0, 25, 50, 100, 250, 500, 'infinity'],
              'error_band_counts': counts.tolist(), 'error_band_shares_percent': shares.tolist(),
              'azure_speedup': speedup,
              'sources': {'model': 'runs/artist-reference-model', 'data': 'data/prepared/artworks-v4',
                          'original_predictions': 'runs/predictions/test-values.csv',
                          'input_metadata': 'runs/predictions/test-input.csv', 'report': 'reports/model-improvement.json'},
              'caveat': 'Բարելավումը կատարել եմ տեղային համակարգչով՝ նախորդ փորձարկման արդյունքներն ուսումնասիրելուց հետո։ Ներկայացված օրինակներն ընտրել եմ ցուցադրության համար։ Ընտրությունը պատահական չէ։'}
    write_json(out / 'chart-data.json', result)
    (out / 'examples.csv').write_text('lot_id,artist,year,area_cm2,technique,actual_eur,predicted_eur,absolute_error_eur\n', encoding='utf-8')
    with (out / 'examples.csv').open('a', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        for e in examples:
            r = e['inputs']
            writer.writerow([e['lot_id'], r['artist'], r['year'], r['area'], r['technique'],
                             f"{e['actual_eur']:.2f}", f"{e['predicted_eur']:.2f}", f"{e['absolute_error_eur']:.2f}"])
    print(json.dumps({'metrics': metrics, 'examples': examples, 'output': str(out)}, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--azure-scaling', type=Path,
                        default=ROOT/'presentation/charts/azure-scaling-source.json',
                        help='Existing captured scaling summary; this script does not contact Azure')
    args = parser.parse_args()
    build(scaling_path=args.azure_scaling if args.azure_scaling.exists() else None)
