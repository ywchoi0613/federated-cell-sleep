"""Validation-only operating-point selection, paired test metrics and Markdown report."""
from pathlib import Path

import numpy as np
import pandas as pd

from .milan import log
from .common import atomic_json, atomic_npz
from .topology import Coordinator

METHOD_LABELS = {
    'always_on': 'Always-on', 'local': 'Local', 'fedavg': 'FedAvg',
    'fedavg_ft': 'FedAvg + FT', 'grouped_fedavg': 'Grouped FedAvg',
    'grouped_fedavg_ft': 'Grouped FedAvg + FT', 'grouped_apfl': 'Grouped APFL',
    'grouped_ditto': 'Grouped Ditto', 'grouped_fedrep': 'Grouped FedRep',
    'grouped_pfedme': 'Grouped pFedMe',
}


def operating_grid(cfg):
    g = cfg['decision']['theta_grid']
    n = int(round((g['stop'] - g['start']) / g['step'])) + 1
    thetas = [round(float(g['start'] + i * g['step']), 6) for i in range(n)]
    return [(t, float(r)) for t in thetas for r in cfg['decision']['rho_grid']]


def validation_sweep(preds, actual, cfg, out):
    coordinator = Coordinator()
    seeds = cfg['train']['seeds']
    points = operating_grid(cfg)
    cp = cfg['grouped12']['common_point']
    common = (float(cp['theta']), float(cp['rho']))
    points = sorted(set(points + [common]))
    rows = []
    for method, P in preds.items():
        log('[validation grid] ' + method)
        for si, seed in enumerate(seeds):
            states = coordinator.grid(P[si], points, cfg['grouped12']['evaluation_chunk_hours'])
            for (theta, rho), st in states.items():
                rows.append(dict(method=method, seed=int(seed), theta=theta, rho=rho,
                                 **coordinator.metrics(actual, st)))
    frame = pd.DataFrame(rows)
    frame.to_csv(Path(out) / 'validation_grid_by_seed.csv', index=False)
    metric = cfg['grouped12']['quality_metric']
    q = float(cfg['decision']['quality_extra_unserved'])
    own = {}
    for method in preds:
        candidates = []
        part = frame[frame.method == method]
        for (th, rho), group in part.groupby(['theta', 'rho']):
            if th <= float(cfg['decision']['theta_select_max']) + 1e-12 and bool((group[metric] <= q + 1e-12).all()):
                candidates.append((-float(group.saving.mean()), float(th), float(rho)))
        if candidates:
            _, th, rho = min(candidates)
            own[method] = {'theta': th, 'rho': rho}
        else:
            # No tuning point satisfied quality; don't fabricate a winner or tune on test.
            own[method] = None
    common_feasible = {}
    for method in preds:
        subset = frame[(frame.method == method) & np.isclose(frame.theta, common[0]) & np.isclose(frame.rho, common[1])]
        common_feasible[method] = bool((subset[metric] <= q + 1e-12).all())
    return own, common_feasible


def error_table(preds, actual, seeds):
    rows, cell_rows = [], []
    for method, P in preds.items():
        for si, seed in enumerate(seeds):
            e = (P[si] - actual) * 100.0
            rows.append(dict(method=method, seed=int(seed), mae=float(np.abs(e).mean()),
                             rmse=float(np.sqrt(np.mean(e ** 2)))))
            for k in range(12):
                cell_rows.append(dict(method=method, seed=int(seed), cell='RU%d' % k,
                                      mae=float(np.abs(e[:, k]).mean()), rmse=float(np.sqrt(np.mean(e[:, k] ** 2)))))
    return pd.DataFrame(rows), pd.DataFrame(cell_rows)


def dominance_table(rows):
    """Positive delta = better FL. Strict and equal-quality dominance are distinguished."""
    out = []
    for policy in rows.policy.unique():
        part = rows[rows.policy == policy]
        for seed in sorted(part.seed.unique()):
            each = part[part.seed == seed].set_index('method')
            if 'local' not in each.index:
                continue
            L = each.loc['local']
            for method in each.index:
                if method in ('local', 'always_on'):
                    continue
                F = each.loc[method]
                deltas = {metric: float((L[metric] - F[metric]) if metric in ('mae', 'rmse', 'unserved_ratio')
                                       else (F[metric] - L[metric]))
                          for metric in ('mae', 'rmse', 'saving', 'unserved_ratio', 'energy_efficiency')}
                same_point = bool(abs(float(L.theta) - float(F.theta)) < 1e-12 and
                                  abs(float(L.rho) - float(F.rho)) < 1e-12)
                vals = list(deltas.values())
                out.append(dict(policy=policy, method=method, seed=int(seed), same_operating_point=same_point,
                                all_five_strict_better=all(v > 1e-12 for v in vals),
                                all_nonworse_and_some_better=all(v >= -1e-12 for v in vals) and any(v > 1e-12 for v in vals),
                                error_energy_strict_and_unserved_nonworse=(all(deltas[x] > 1e-12 for x in
                                    ('mae', 'rmse', 'saving', 'energy_efficiency')) and deltas['unserved_ratio'] >= -1e-12),
                                **{'improvement_' + k: v for k, v in deltas.items()}))
    return pd.DataFrame(out)


def evaluate_test(preds, actual, cfg, own, out):
    out = Path(out)
    coordinator = Coordinator()
    seeds = cfg['train']['seeds']
    errors, cell_errors = error_table(preds, actual, seeds)
    errors.to_csv(out / 'test_errors_by_seed.csv', index=False)
    cell_errors.to_csv(out / 'debug_cell_errors.csv', index=False)
    cp = cfg['grouped12']['common_point']
    common = (float(cp['theta']), float(cp['rho']))
    rows, decisions = [], {}
    for method, P in preds.items():
        log('[test] ' + method)
        policy_points = {'common': common}
        if own[method] is not None:
            policy_points['own_validation'] = (own[method]['theta'], own[method]['rho'])
        for si, seed in enumerate(seeds):
            states = coordinator.grid(P[si], list(policy_points.values()), cfg['grouped12']['evaluation_chunk_hours'])
            er = errors[(errors.method == method) & (errors.seed == seed)].iloc[0]
            for policy, point in policy_points.items():
                st = states[point]
                rows.append(dict(policy=policy, method=method, seed=int(seed), theta=point[0], rho=point[1],
                                 mae=float(er.mae), rmse=float(er.rmse), **coordinator.metrics(actual, st)))
                decisions['%s__%s__seed%d' % (policy, method, seed)] = st
    for seed in seeds:
        metrics = coordinator.metrics(actual, np.ones_like(actual, dtype=np.int8))
        for policy in ('common', 'own_validation'):
            rows.append(dict(policy=policy, method='always_on', seed=int(seed), theta=np.nan, rho=np.nan,
                             mae=np.nan, rmse=np.nan, **metrics))
    frame = pd.DataFrame(rows)
    frame.to_csv(out / 'test_metrics_by_seed.csv', index=False)
    frame[frame.policy == 'common'].to_csv(out / 'test_common_by_seed.csv', index=False)
    frame[frame.policy == 'own_validation'].to_csv(out / 'test_own_validation_by_seed.csv', index=False)
    atomic_npz(out / 'test_decisions.npz', **decisions)
    dom = dominance_table(frame)
    dom.to_csv(out / 'dominance_vs_local.csv', index=False)
    metrics = ['mae', 'rmse', 'saving', 'unserved_ratio', 'extra_unserved', 'energy_efficiency', 'energy_kwh']
    summary = frame.groupby(['policy', 'method'])[metrics].agg(['mean', 'std'])
    summary.columns = ['%s_%s' % col for col in summary.columns]
    summary.reset_index().to_csv(out / 'test_summary.csv', index=False)
    return frame, dom, summary


def write_report(out, cfg, selected, sizes, locked, metrics, dominance, summary):
    """Render the selected checkpoints, policies and test results as Markdown."""
    point = locked['common_point']
    methods = cfg['grouped12']['methods']
    lines = ['# Twelve-cell experiment', '']
    if cfg.get('_smoke_test'):
        lines += ['> **Smoke test.** One seed, two rounds and a small LSTM check the pipeline. '
                  'These numbers are unsuitable for comparing methods.', '']
    lines += [
        'Three business cells (RU0–RU2) and nine residential cells (RU3–RU11) share one sleep scheduler. '
        'Each cell uses an hourly Milan traffic trace. Its neighbors follow a simulated hexagonal layout.',
        '', '## Data and selection', '',
        '- Grid IDs in RU order are `%s`.' % ', '.join(map(str, selected['cells'])),
        '- Common capacity C is %.10g activity units. The largest pairwise training correlation is %.6f.'
        % (selected['C'], selected['max_pair_corr']),
        '- Each cell contributes %d training, %d validation and %d test targets.'
        % (sizes['train'], sizes['val'], sizes['test']),
        '- The run uses seeds `%s`.' % cfg['train']['seeds'],
        '- The common policy fixes θ at %.2f and ρmax at %.2f.' % (point['theta'], point['rho']),
        '- Separate policies maximize mean validation saving subject to `%s <= %.4g` on every seed. '
        'Ties favor lower θ and then lower ρmax.' % (locked['quality_metric'], locked['quality_limit']),
        '', '## Checkpoints', '',
        'Local keeps the best validation epoch for each cell and seed. The table shows its epoch limit. '
        'Each federated method minimizes validation MAE across cells and seeds. Ties favor an earlier '
        'round and then a smaller candidate index. Both cell groups use the same selected round. '
        'The fine-tuning candidates are `%s` epochs.' % cfg['finetune']['epochs'],
        '', '| Method | Round or limit | FT epochs | Tuned parameter | Own θ | Own ρmax | Common policy feasible |',
        '|---|---:|---:|---|---:|---:|:---:|'
    ]
    for method in methods:
        model = locked['models'][method]
        own = locked['own_points'].get(method) or {}
        hp = ', '.join('%s = %s' % item for item in model.get('hp', {}).items()) or '—'
        lines.append('| %s | %s | %s | %s | %s | %s | %s |' % (
            METHOD_LABELS[method], model['rounds'], model.get('ft_epochs', '—'), hp,
            own.get('theta', '—'), own.get('rho', '—'),
            'Yes' if locked['common_point_validation_feasible'][method] else 'No'))
    for policy, title in [('common', 'Common thresholds'), ('own_validation', 'Thresholds selected per method')]:
        lines += [
            '', '## ' + title, '',
            'Values show the mean and sample standard deviation across seeds. Errors are in percentage '
            'points of C. Unserved traffic includes all demand that exceeds available capacity.', '',
            '| Method | MAE (pp) ↓ | RMSE (pp) ↓ | Saving (%) ↑ | Unserved (%) ↓ | Efficiency (C·h/kWh) ↑ |',
            '|---|---:|---:|---:|---:|---:|'
        ]
        for method in ['always_on'] + methods:
            if (policy, method) not in summary.index:
                lines.append('| %s | No feasible policy | — | — | — | — |' % METHOD_LABELS[method])
                continue
            row = summary.loc[(policy, method)]
            values = []
            for metric in ('mae', 'rmse', 'saving', 'unserved_ratio', 'energy_efficiency'):
                mean, sd = row[metric + '_mean'], row[metric + '_std']
                factor = 100 if metric in ('saving', 'unserved_ratio') else 1
                values.append('—' if pd.isna(mean) else ('%.5f' % (mean * factor)
                              if pd.isna(sd) else '%.5f ± %.5f' % (mean * factor, sd * factor)))
            lines.append('| %s | %s |' % (METHOD_LABELS[method], ' | '.join(values)))
    lines += [
        '', '## Paired comparisons with Local', '',
        'Each entry lists seed IDs at the common thresholds. The second column requires a strict '
        'improvement in all five metrics. The third also accepts ties in the unserved fraction '
        'when the other four metrics improve.', '',
        '| Method | All five improve | Four improve and unserved traffic does not increase |',
        '|---|---|---|'
    ]
    common = dominance[dominance.policy == 'common']
    for method in methods:
        if method == 'local':
            continue
        pairs = common[common.method == method]
        def seed_ids(flag):
            return ', '.join(map(str, sorted(pairs.loc[pairs[flag], 'seed']))) or '—'
        lines.append('| %s | %s | %s |' % (METHOD_LABELS[method], seed_ids('all_five_strict_better'),
                                            seed_ids('error_energy_strict_and_unserved_nonworse')))
    lines += [
        '', '## Interpretation', '',
        'These comparisons are exploratory. The personalized updates use Adam and differ in work '
        'per round. Compare gradient batches in `training_jobs.csv` before interpreting run time.', '',
        'The files `dominance_vs_local.csv` and `debug_cell_errors.csv` contain paired changes and '
        'per-cell errors, respectively.', ''
    ]
    Path(out, 'report.md').write_text('\n'.join(lines), encoding='utf-8')
