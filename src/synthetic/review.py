"""The fixed two-checkpoint Milestone 9 review experiment."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import zipfile

import numpy as np

from synthetic.past_only_probe import ROUTES, bootstrap_difference

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "docs/physiology_review/PROTOCOL.json"
ROUTE_NAMES = ("Carbohydrates at origin", "Carbohydrates 30 minutes earlier",
               "Insulin at origin", "Insulin 30 minutes earlier")


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as handle:
        for block in iter(lambda: handle.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def prepare_bundles(config: dict, bundle_root: Path) -> None:
    """Only unpack the eight hash-pinned required files, if not already present."""
    for model in config['models']:
        for name, expected in model['bundle_sha256'].items():
            target = bundle_root / model['relative_bundle'] / name
            if not target.exists():
                archive = ROOT / 'temp/archives/kronlstm_selected_bundles.zip'
                if not archive.exists():
                    raise ValueError(f"Missing supplied checkpoint file: {target}")
                member = f"data/output/runs/metabonet/{model['relative_bundle']}/{name}"
                with zipfile.ZipFile(archive) as packed:
                    data = packed.read(member)
                if hashlib.sha256(data).hexdigest() != expected:
                    raise ValueError(f"Archive checkpoint hash mismatch: {member}")
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
            if digest(target) != expected:
                raise ValueError(f"Checkpoint hash mismatch: {target}")


def publish(config: dict, run: Path, output: Path) -> dict:
    records = json.loads((run / 'comparison.json').read_text())
    if [r['label'] for r in records] != ['default', 'synthetic']:
        raise ValueError('The public test requires exactly the default and synthetic checkpoints')
    result = {'schema_version': 1, 'command': config['command'], 'selection': config['selection'],
              'protocol': '288 past/current steps; every future input withheld; memory reset per origin',
              'origins': config['windows']['origins'], 'people': config['windows']['people'],
              'models': [], 'intervals': 'paired person bootstrap, 2000 draws, seed 42; descriptive, no multiplicity correction'}
    baseline = None
    flat = []
    for record, preset in zip(records, config['models'], strict=True):
        if record['windows_sha256'] != config['windows']['sha256'] or record['weights_sha256'] != preset['bundle_sha256']['best_model.pt']:
            raise ValueError('Run does not match the fixed public protocol')
        with np.load(run / f"{record['label']}.npz", allow_pickle=False) as loaded:
            data = {k: loaded[k].copy() for k in loaded.files}
        if len(data['base']) != result['origins'] or len(np.unique(data['subjects'])) != result['people']:
            raise ValueError('Public cohort size mismatch')
        if baseline is None:
            baseline = data
        for key in ('keys', 'subjects', 'truth'):
            same = np.array_equal(data[key], baseline[key], equal_nan=True) if key == 'truth' else np.array_equal(data[key], baseline[key])
            if not same:
                raise ValueError('Checkpoints were not evaluated on the same ordered origins and targets')
        if not np.isfinite(data['base']).all() or abs(data['per_origin_mard'].mean() - record['mard']) > 1e-6:
            raise ValueError('Invalid prediction or accuracy record')
        item = {'label': record['label'], 'name': preset['name'], 'mard': record['mard'], 'mae_mgdl': record['mae_mgdl'],
                'weights_sha256': record['weights_sha256'], 'windows_sha256': record['windows_sha256'],
                'architecture_source_sha256': record['architecture_source_sha256'], 'routes': {},
                'predictions_sha256': digest(run / f"{record['label']}.npz"),
                'mard_difference_vs_default': bootstrap_difference(baseline['per_origin_mard'], data['per_origin_mard'], data['subjects'])}
        for route, (_, _, sign) in ROUTES.items():
            means = [float(data[f'delta__{route}__{size}'][:, 23].astype(float).mean()) for size in (30, 60, 90)]
            d = data[f'delta__{route}__60'].astype(float)
            share = float((sign * d[:, 23] > 0).mean())
            sign_pass = bool(sign * means[1] > 0 and share >= .8 and (sign < 0 or d[:, 11].mean() > 0))
            dose_pass = bool(np.all(np.diff(sign * np.asarray(means)) > 0))
            saved = record['routes'][route]
            if abs(means[1] - saved['mean_change_120min_mgdl']) > 1e-4 or sign_pass != saved['sign'] or dose_pass != saved['dose']:
                raise ValueError('Response summaries disagree with saved per-origin measurements')
            base_share = (sign * baseline[f'delta__{route}__60'][:, 23] > 0).astype(float)
            value = {'sign': sign_pass, 'dose': dose_pass, 'correct_sign_share': share,
                     'mean_change_120min_mgdl': means[1], 'mean_curve_mgdl': d.mean(axis=0).tolist(),
                     'correct_sign_share_difference': bootstrap_difference(base_share, (sign * d[:, 23] > 0).astype(float), data['subjects'])}
            item['routes'][route] = value
            flat.append({'model': preset['name'], 'route': route, 'sign': sign_pass, 'dose': dose_pass,
                         'correct_sign_percent': share * 100, 'change_120min_mgdl': means[1]})
        item['sign_passes'] = sum(v['sign'] for v in item['routes'].values())
        item['dose_passes'] = sum(v['dose'] for v in item['routes'].values())
        result['models'].append(item)
    output.mkdir(parents=True, exist_ok=True)
    (output / 'comparison.json').write_text(json.dumps(result, indent=2) + '\n', encoding='utf-8')
    with (output / 'comparison.csv').open('w', newline='', encoding='utf-8') as handle:
        writer = csv.DictWriter(handle, fieldnames=list(flat[0])); writer.writeheader(); writer.writerows(flat)
    left, right = result['models']
    lines = ['# Milestone 9 physiological review test', '',
             '**Two checkpoints only:** default one-day KronLSTM (R.119 scratch) and the synthetic pretrain '
             '(R.120) selected for its strongest directional-response result among the evaluated one-day synthetic checkpoints.', '',
             f"All {result['origins']:,} matched origins from {result['people']} people use 24 hours of history, "
             'no future values, and a fresh recurrent state at every origin.', '',
             f"**Directional-response checks: {left['sign_passes']}/4 default versus {right['sign_passes']}/4 synthetic.**", '',
             '| Physiological measure | Default KronLSTM | Synthetic pretrain |', '|---|---:|---:|']
    for route, name in zip(ROUTES, ROUTE_NAMES, strict=True):
        a, b = left['routes'][route], right['routes'][route]
        lines.append(f"| {name}: correct-sign forecasts at 120 min | {100*a['correct_sign_share']:.1f}% | {100*b['correct_sign_share']:.1f}% |")
    lines += ['', f"Dose monotonicity: {left['dose_passes']}/4 default, {right['dose_passes']}/4 synthetic. "
              f"Forecast MARD: {left['mard']:.3f}% default, {right['mard']:.3f}% synthetic. "
              'The demonstrated benefit is selected treatment-response consistency; lower forecasting error is not claimed.', '',
              'The directional check uses a 60 g meal or 6 U bolus. Sign passes require the expected mean direction and at least 80% correct-sign origins at '
              '120 minutes; meals also require a positive mean at 60 minutes. Dose tests use 30/60/90 g '
              'carbohydrates and 3/6/9 U insulin. All four routes and dose outcomes are retained.', '',
              '![Two-checkpoint physiological responses](responses.png)', '',
              'This known-person monitoring benchmark is not an untouched clinical validation. Early response '
              'artifacts remain; passing endpoint checks does not certify the entire trajectory. The selected '
              'synthetic checkpoint uses ordinary forecast loss, not physiological consistency loss.', '',
              'Run from the prepared repository environment:', '', '```powershell', config['command'], '```', '',
              '[Full technical report](../../research/SYNTHETIC_MODELING.md). Raw predictions stay outside Git.', '']
    (output / 'COMPARISON.md').write_text('\n'.join(lines), encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    plot_names = ('60 g carbohydrates at origin', '60 g carbohydrates 30 minutes earlier',
                  '6 U insulin at origin', '6 U insulin 30 minutes earlier')
    for axis, route, name in zip(axes.flat, ROUTES, plot_names, strict=True):
        for item in result['models']:
            axis.plot(np.arange(1, 25) * 5, item['routes'][route]['mean_curve_mgdl'], label=item['name'])
        axis.axhline(0, color='#777777', linewidth=.7); axis.set_title(name)
        axis.set_xlabel('Minutes after origin'); axis.set_ylabel('Forecast change (mg/dL)'); axis.grid(alpha=.2)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='lower center', ncol=2)
    fig.suptitle('Default and synthetic KronLSTM physiological responses')
    fig.tight_layout(rect=(0, .07, 1, .94)); fig.savefig(output / 'responses.png', dpi=170, bbox_inches='tight'); plt.close(fig)
    return result


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--reference-repo', type=Path, default=ROOT.parent / 'glucose_forecasting_metabonet')
    p.add_argument('--bundle-root', type=Path, default=ROOT / 'data/cache/forecasting_checkpoints/data/output/runs/metabonet')
    p.add_argument('--windows', type=Path, default=ROOT / 'data/processed/physiology_review/windows.npz')
    p.add_argument('--output', type=Path, default=ROOT / 'docs/results/physiological_response')
    args = p.parse_args()
    config = json.loads(CONFIG.read_text())
    try:
        prepare_bundles(config, args.bundle_root)
        if not args.windows.is_file() or digest(args.windows) != config['windows']['sha256']:
            raise ValueError(f"Supply the frozen review windows at {args.windows}; see docs/physiology_review/README.md")
        architecture = args.reference_repo / 'src/kronlstm/model.py'
        if not architecture.is_file() or digest(architecture) != config['architecture_sha256']:
            raise ValueError('The original forecasting runtime is required; supply --reference-repo with the documented version')
    except ValueError as error:
        p.error(str(error))
    run = ROOT / 'data/output/physiology_review/two_checkpoint'
    command = [sys.executable, str(ROOT / 'scripts/run_milestone9_checkpoints.py'), '--forecasting-repo', str(args.reference_repo),
               '--windows', str(args.windows), '--out', str(run), '--batch-size', '32']
    for model in config['models']:
        command += ['--run', f"{model['label']}={args.bundle_root / model['relative_bundle']}"]
    subprocess.run(command, cwd=ROOT, check=True)
    result = publish(config, run, args.output)
    print(f"\nReview complete: {result['models'][0]['sign_passes']}/4 default -> {result['models'][1]['sign_passes']}/4 synthetic directional checks.")
    print(f"Report: {args.output / 'COMPARISON.md'}")


if __name__ == '__main__':
    main()
