"""Select three business and nine residential traces from training statistics.

Map the selected traces to a logical topology independently of geography."""
from pathlib import Path

import numpy as np
import pandas as pd

from . import milan
from .common import atomic_json, atomic_npz


def select_cells12(H, cfg):
    s = cfg['selection']
    st, wd_days = milan.square_stats(H, cfg)
    bus, res = milan.candidates(st, s)
    if len(bus) < 3 or len(res) < 9:
        raise ValueError('Strict candidates insufficient: business=%d residential=%d; no automatic relaxation.'
                         % (len(bus), len(res)))
    bs = s.get('business_squares', 'auto')
    rs = s.get('residential_squares', 'auto')
    for value, n, allowed, name in ((bs, 3, set(bus.square), 'business_squares'),
                                   (rs, 9, set(res.square), 'residential_squares')):
        if value != 'auto':
            if not isinstance(value, list) or len(value) != n or len(set(value)) != n:
                raise ValueError('%s must be auto or %d distinct IDs.' % (name, n))
            if not set(value).issubset(allowed):
                raise ValueError('%s includes IDs outside the strict TRAIN-based candidate criteria.' % name)
    pool = res.sort_values(['eve_day', 'square'], ascending=[False, True]).head(
        int(s['residential'].get('pool_size', 200))).sort_values(['wd_max', 'square'])
    if rs != 'auto':
        pool = res.set_index('square').loc[rs].reset_index().sort_values(['wd_max', 'square'])
    all_ids = sorted(set(int(c) for c in bus.square) | set(int(c) for c in pool.square))
    Z = milan.standardized_traces(H, cfg, wd_days, all_ids)
    mat = np.column_stack([Z[c] for c in all_ids])
    corr = mat.T @ mat / len(mat)
    pos = {c: i for i, c in enumerate(all_ids)}
    limit = float(s['max_pair_corr'])

    def compatible(c, chosen):
        return all(c != p and corr[pos[c], pos[p]] < limit for p in chosen)

    rid = [int(x) for x in pool.square]
    maxima = st.set_index('square')['wd_max'].to_dict()
    options = []
    if rs != 'auto':
        options = [sorted(int(x) for x in rs)]
    else:
        for start in range(len(rid)):
            chosen = []
            for c in rid[start:]:
                if compatible(c, chosen):
                    chosen.append(c)
                    if len(chosen) == 9:
                        options.append(chosen)
                        break
    options.sort(key=lambda v: (max(maxima[c] for c in v) / min(maxima[c] for c in v),
                                -float(np.median([maxima[c] for c in v])), tuple(v)))
    best = None
    lo, hi = s['business_to_residential_max']
    for residential in options:
        if not all(compatible(c, residential[:i]) for i, c in enumerate(residential)):
            continue
        reference = float(np.median([maxima[c] for c in residential]))
        bc = bus.copy()
        bc['ratio_to_res'] = bc.wd_max / reference
        bc['score'] = bc.day_eve * (1.0 - bc.weekend_ratio)
        bc = bc[(bc.ratio_to_res >= lo) & (bc.ratio_to_res <= hi)]
        order = [int(x) for x in bc.sort_values(['score', 'square'], ascending=[False, True]).square]
        if bs != 'auto':
            order = [int(x) for x in bs]
            if not set(order).issubset(set(bc.square)):
                continue
        company = []
        for c in order:
            if compatible(c, residential + company):
                company.append(c)
                if len(company) == 3:
                    best = (sorted(company), sorted(residential))
                    break
        if best:
            break
    if best is None:
        raise ValueError('No 3+9 set satisfies the predeclared load-ratio and correlation rules. '
                         'Review TRAIN-only candidate CSVs / increase pool_size; no test-based reselection.')
    cells = best[0] + best[1]
    days, _ = milan.calendar(cfg)
    A = H.reshape(len(days), 24, -1)[wd_days][:, :, [c - 1 for c in cells]].reshape(-1, 12)
    C = float(A.max())
    if not np.isfinite(C) or C <= 0:
        raise ValueError('Invalid common capacity C.')
    summary = []
    lookup = st.set_index('square')
    for i, c in enumerate(cells):
        v = lookup.loc[c]
        summary.append(dict(cell='RU%d' % i, group='business' if i < 3 else 'residential',
                            square=c, peak_hour=int(v.peak_hour), day_eve=float(v.day_eve),
                            weekend_ratio=float(v.weekend_ratio), wd_max_pct=float(100 * v.wd_max / C)))
    pair = max(float(corr[pos[a], pos[b]]) for i, a in enumerate(cells) for b in cells[i + 1:])
    return dict(cells=cells, C=C, summary=summary, max_pair_corr=pair,
                n_business_candidates=len(bus), n_residential_candidates=len(res),
                selection_rule='TRAIN only; strict original type/load-ratio rules; res pool enlarged to %d'
                               % int(s['residential']['pool_size']),
                topology_note='Milan trace IDs mapped to a synthetic hexagonal topology; not geographic adjacency'), bus, res


def prepare_data(cfg, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    cache = Path(cfg['paths']['cache_dir']) / 'hourly_all.npz'
    if not cache.exists() and not Path(cfg['paths']['raw_dir']).is_dir():
        raise FileNotFoundError('Neither cached hourly data nor data/raw directory is available.')
    had_cache = cache.exists()
    H, missing = milan.aggregate_hourly(cfg)
    if not np.isfinite(H).all() or np.any(H < 0):
        raise ValueError('Hourly data contain negative/nonfinite values.')
    # Save candidates before selection so a failed selection can be investigated.
    stats, _ = milan.square_stats(H, cfg)
    bc, rc = milan.candidates(stats, cfg['selection'])
    bc.to_csv(out / 'business_candidates.csv', index=False)
    rc.to_csv(out / 'residential_candidates.csv', index=False)
    selected, _, _ = select_cells12(H, cfg)
    series = milan.build_series(H, selected, cfg)
    samples = milan.make_samples(series, cfg)
    arrays = {'scaler_min': samples['scaler']['min'], 'scaler_max': samples['scaler']['max'],
              'lags': np.asarray(samples['lags'])}
    for split in ('train', 'val', 'test'):
        for key in ('X', 'y', 't', 'hour'):
            arrays[split + '_' + key] = samples[split][key]
        arrays[split + '_date'] = np.asarray([str(d) for d in samples[split]['date']])
        if not len(samples[split]['y']):
            raise ValueError('Empty %s split.' % split)
    atomic_npz(out / 'samples.npz', **arrays)
    atomic_json(out / 'selection.json', selected)
    rows = pd.DataFrame(series['L'], columns=['RU%d' % i for i in range(12)])
    rows.insert(0, 'hour', np.arange(len(rows)) % 24)
    rows.insert(0, 'date', [str(series['dates'][i // 24]) for i in range(len(rows))])
    rows.to_csv(out / 'loads_weekdays.csv', index=False)
    atomic_json(out / 'data_info.json', dict(samples_per_cell={k: len(samples[k]['y']) for k in ('train','val','test')},
                                           missing_hour_indices=np.asarray(missing).tolist(),
                                           capacity_C=selected['C'],
                                           source='existing hourly cache' if had_cache else 'raw files',
                                           weekdays_only=True, lags=samples['lags']))
    return selected, {k: len(samples[k]['y']) for k in ('train', 'val', 'test')}


def load_arrays(path, mode, splits=('train', 'val')):
    # Only requested splits are loaded: training/tuning callers never load test arrays.
    with np.load(path, allow_pickle=False) as z:
        mn = z['scaler_min'].copy() if mode == 'per_cell_minmax' else np.zeros(12)
        mx = z['scaler_max'].copy() if mode == 'per_cell_minmax' else np.ones(12)
        rng = np.maximum(mx - mn, 1e-9)
        result = {'mn': mn, 'mx': mx}
        for split in splits:
            X, y = z[split + '_X'], z[split + '_y']
            result[split] = dict(X=(X - mn[None, :, None]) / rng[None, :, None],
                                 y=(y - mn[None, :]) / rng[None, :], actual=y.copy(),
                                 date=z[split + '_date'].copy(), hour=z[split + '_hour'].copy())
    return result
