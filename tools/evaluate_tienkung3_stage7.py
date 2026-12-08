"""Evaluate completed Stage 7 policies. Select on validation before opening the independent test split."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import sys

import numpy as np
import torch


def file_digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, data):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=Path('results/tienkung3_stage7'))
    parser.add_argument('--train-dir', type=Path, help='defaults to <root>/train')
    parser.add_argument('--baseline', type=Path, default=Path('checkpoints/tienkung3_stage6_init.pt'))
    parser.add_argument('--manifest', type=Path, default=Path('assets/tienkung3/stage7/dataset.json'))
    parser.add_argument('--eval-data', type=Path, default=Path('data/tienkung3_eval'))
    parser.add_argument('--train-data', type=Path, default=Path('data/tienkung3'))
    args = parser.parse_args()
    root = args.root.resolve()
    run = (args.train_dir or root / 'train').resolve()
    last = torch.load(run / 'last.pt', weights_only=False, map_location='cpu')
    if last['iteration'] != 12000 or last['args']['iterations'] != 12000:
        raise ValueError('Stage 7 final evaluation requires completed iteration 12000')
    del last
    ckpts = {int(p.stem.split('_')[1]): p for p in sorted(run.glob('ckpt_[0-9][0-9][0-9][0-9][0-9][0-9].pt'))}
    if not set(range(2000, 12001, 2000)).issubset(ckpts):
        raise FileNotFoundError('A scheduled Stage 7 milestone is missing')
    baseline = args.baseline.resolve()
    for ck in [baseline, *ckpts.values()]:
        if not ck.is_file():
            raise FileNotFoundError(ck)
    manifest_path = args.manifest.resolve()
    data = json.loads(manifest_path.read_text())
    sources = [Path(__file__), Path('src/partymimic/evaluate.py'), manifest_path]
    protocol = [file_digest(p) for p in sources]
    out = root / 'evaluation'
    out.mkdir(exist_ok=True)
    seed = 17

    def rollout(label, ckpt, splitdir, rows, extra=()):
        destination = out / (label + '.json')
        signature = [file_digest(ckpt), *protocol, list(extra), seed]
        if destination.exists():
            result = json.loads(destination.read_text())
            if result.get('signature') == signature:
                return result
        cmd = [sys.executable, '-u', '-m', 'partymimic.evaluate', '--robot', 'tienkung3',
               '--run_dir', str(ckpt.parent), '--ckpt', str(ckpt), '--motion_dir', str(splitdir),
               '--out', str(destination.with_suffix('.partial')), '--seed', str(seed), *extra]
        print(f'Evaluating {label} ({len(rows)} clips)', flush=True)
        with (out / (label + '.log')).open('w') as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
        partial = destination.with_suffix('.partial')
        result = json.loads(partial.read_text())
        if set(result['per_clip']) != {Path(r['path']).stem for r in rows}:
            raise ValueError(f'{label}: unexpected clip coverage')
        result['signature'] = signature
        write_json(destination, result)
        partial.unlink()
        print(f"{label} return {result['norm_return']:.4f}, failed {result['fail_rate']:.3%}", flush=True)
        return result

    def evaluate_split(label, ck, split, extra=()):
        return rollout(label, ck, args.eval_data.resolve() / split, data[split], extra)

    def metrics(result, rows):
        names = [Path(row['path']).stem for row in rows]
        fail = result['per_clip_failures']
        return dict(clips=len(names), return_mean=statistics.mean(result['per_clip'][n] for n in names),
                    success=1-statistics.mean(fail[n] for n in names) / result['rollouts_per_clip'],
                    progress=statistics.mean(result['per_clip_progress'][n] for n in names),
                    body_rmse_m=statistics.mean(result['per_clip_body_rmse_m'][n] for n in names),
                    root_rmse_m=statistics.mean(result['per_clip_root_rmse_m'][n] for n in names))

    # Test outputs do not enter selection. Normalized return is averaged equally across validation clips.
    baseline_val = evaluate_split('val_stage6', baseline, 'validation')
    validation = {i: evaluate_split(f'val_{i:06d}', ckpt, 'validation') for i, ckpt in ckpts.items()}
    best = max(validation, key=lambda i: (validation[i]['norm_return'], -validation[i]['fail_rate'], i))
    candidate = run / 'best_generalization.pt'
    temp = candidate.with_suffix('.selecting')
    temp.unlink(missing_ok=True)
    temp.symlink_to(ckpts[best].name)
    os.replace(temp, candidate)
    selection = dict(rule='validation mean per-clip normalized return, then success, then latest iteration',
                     iteration=best, checkpoint=str(ckpts[best]), sha256=file_digest(candidate), seed=seed,
                     stage6=metrics(baseline_val, data['validation']),
                     validation={i: metrics(v, data['validation']) for i, v in validation.items()})
    write_json(out / 'selection.json', selection)

    test = evaluate_split('test_selected', ckpts[best], 'test')
    base = evaluate_split('test_stage6', baseline, 'test')
    final = test if best == 12000 else evaluate_split('test_012000', ckpts[12000], 'test')
    dr_opts = ('--dr_from', 'self', '--dr_profile', 'extended', '--repeats', '3')
    dr = evaluate_split('test_dr_selected', ckpts[best], 'test', dr_opts)
    push = evaluate_split('test_dr_push_selected', ckpts[best], 'test', (*dr_opts, '--push_xy', '0.35'))
    train = {'rollouts_per_clip': 1}
    train_rows = sorted(data['train'], key=lambda row: (row['frames'], row['path']))
    for idx in range(0, len(train_rows), 512):
        rows = train_rows[idx:idx + 512]
        shard = out / 'train_shards' / f'{idx:05d}'
        shard.mkdir(parents=True, exist_ok=True)
        for row in rows:
            path = args.train_data.resolve() / row['path']
            link = shard / path.name
            if not link.exists():
                link.symlink_to(path)
        batch = rollout(f'train_{idx:05d}', ckpts[best], shard, rows)
        for key, values in batch.items():
            if key.startswith('per_clip'):
                train.setdefault(key, {}).update(values)
    assert len(train['per_clip']) == len(train_rows)
    write_json(out / 'train_per_clip.json', train)
    scores = {name: metrics(result, data[split]) for name, result, split in [
        ('train_selected', train, 'train'), ('test_stage6', base, 'test'), ('test_selected', test, 'test'),
        ('test_final', final, 'test'), ('test_dr_selected', dr, 'test'), ('test_dr_push_selected', push, 'test')]}
    categories = {}
    for label, result, split in [('train_selected', train, 'train'), ('test_stage6', base, 'test'),
                                 ('test_selected', test, 'test'), ('test_dr_selected', dr, 'test'),
                                 ('test_dr_push_selected', push, 'test')]:
        tags = sorted({tag for row in data[split] for tag in row['hard_categories']})
        categories[label] = {tag: metrics(result, [r for r in data[split] if tag in r['hard_categories']]) for tag in tags}
    assert all(math.isfinite(value) for score in scores.values() for value in score.values())
    by_family = {}
    for row in data['test']:
        name = Path(row['path']).stem
        by_family.setdefault(row['family'], []).append(test['per_clip'][name] - base['per_clip'][name])
    sums = np.array([sum(v) for v in by_family.values()])
    sizes = np.array([len(v) for v in by_family.values()])
    draws = np.random.default_rng(seed).integers(len(sizes), size=(10000, len(sizes)))
    differences = sums[draws].sum(axis=1) / sizes[draws].sum(axis=1)
    paired = dict(mean=float(sums.sum() / sizes.sum()), families=len(sizes), repetitions=len(draws),
                  family_bootstrap_95=np.quantile(differences, [.025, .975]).tolist(),
                  improved=sum(d > 0 for family in by_family.values() for d in family))
    write_json(out / 'summary.json', dict(selection=selection, scores=scores, hard_categories=categories,
               test_paired_return_vs_stage6=paired,
               perturbation=dict(repeats=3, seed=seed, interval_s=1., component_range_m_s=[-.35, .35],
                                 pushes=push['pushes'], episodes_pushed=push['episodes_pushed'])))
    print(json.dumps(scores, indent=2), flush=True)


if __name__ == '__main__':
    main()
