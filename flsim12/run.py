"""Train and evaluate traffic forecasts on a twelve-cell network."""
import argparse
import copy
import datetime
import fcntl
import os
import platform
import shutil
import signal
import sys
from pathlib import Path

# Prevent BLAS thread multiplication even when launched without the shell wrapper.
for _env in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ.setdefault(_env, '1')

import numpy as np
import pandas as pd
import yaml

from .milan import as_date, log
from .model import make_backend, predict_cells
from .common import atomic_json, atomic_npz, digest, file_hash, load_config, read_json
from .data12 import load_arrays, prepare_data
from .evaluation import (METHOD_LABELS, evaluate_test, validation_sweep, write_report)
from .topology import topology_description
from .training import run_ft_job, run_job, run_tasks

TRAIN_METHODS = ('local', 'fedavg', 'grouped_fedavg', 'grouped_apfl', 'grouped_ditto', 'grouped_fedrep', 'grouped_pfedme')
FT_METHODS = {'fedavg_ft': 'fedavg', 'grouped_fedavg_ft': 'grouped_fedavg'}
ALL_METHODS = set(TRAIN_METHODS) | set(FT_METHODS)


def validate(cfg):
    if set(cfg['grouped12']['methods']) != ALL_METHODS:
        raise ValueError('This runner expects all nine predictive methods; edit code explicitly to change the protocol.')
    if cfg['model']['optimizer'] != 'adam':
        raise ValueError('The personalized client updates require Adam.')
    if cfg['grouped12']['checkpoint_rule'] != 'mean_validation_min':
        raise ValueError('Unsupported checkpoint rule.')
    seeds = cfg['train']['seeds']
    if not seeds or len(set(seeds)) != len(seeds) or any(not isinstance(s, int) or s < 0 for s in seeds):
        raise ValueError('Use distinct nonnegative integer seeds.')
    if int(cfg['train']['workers']) < 1 or int(cfg['train']['max_rounds']) < 1:
        raise ValueError('workers and max_rounds must be positive.')
    if cfg['train']['local_max_epochs'] != cfg['train']['max_rounds'] * cfg['train']['local_epochs_E']:
        raise ValueError('Keep Local max epochs = FL max_rounds * local_epochs_E.')
    ft = cfg['finetune']['epochs']
    if not ft or any(not isinstance(e, int) or e < 0 for e in ft):
        raise ValueError('Fine-tuning epochs must be nonnegative integers.')
    for algo in ('apfl', 'ditto', 'fedrep', 'pfedme'):
        if not cfg['pfl']['grid'].get(algo):
            raise ValueError('Missing tuning candidates: ' + algo)
    if cfg['grouped12']['quality_metric'] not in ('unserved_ratio', 'extra_unserved'):
        raise ValueError('Unsupported quality metric.')
    tr, va, te = [list(map(as_date, cfg['data'][k])) for k in ('train', 'val', 'test')]
    if not (tr[0] <= tr[1] < va[0] <= va[1] < te[0] <= te[1]):
        raise ValueError('Train/validation/test periods must be strictly ordered and disjoint.')
    if cfg['model']['scaler'] not in ('per_cell_minmax', 'global_c'):
        raise ValueError('Unsupported scaler.')


def input_fingerprint(cfg):
    cache = Path(cfg['paths']['cache_dir']) / 'hourly_all.npz'
    if cache.exists():
        return {'mode': 'cache', 'sha256': file_hash(cache), 'size': cache.stat().st_size}
    raw = Path(cfg['paths']['raw_dir'])
    if not raw.is_dir():
        raise FileNotFoundError('Supply data/cache/hourly_all.npz or daily inputs in data/raw/. See README.md.')
    files = [[p.name, p.stat().st_size, p.stat().st_mtime_ns] for p in sorted(raw.iterdir()) if p.is_file()]
    if not files:
        raise FileNotFoundError('No inputs found. Supply data/cache/hourly_all.npz or daily files under data/raw/.')
    return {'mode': 'raw_metadata', 'files': files}


def source_fingerprint():
    paths = Path(__file__).parent.glob('*.py')
    return {'flsim12/' + p.name: file_hash(p) for p in sorted(paths)}


def protocol_cfg(cfg):
    c = copy.deepcopy(cfg)
    c['train'].pop('workers', None)  # changing worker count is safe when resuming
    c['paths'].pop('results_dir', None)
    return c


def training_cfg(cfg):
    result = {k: copy.deepcopy(cfg[k]) for k in ('model', 'train', 'finetune', 'pfl')}
    result['train'].pop('workers', None)
    return result


def make_job(out, samples, cfg, method, seed, hp, candidate, rounds, phase, experiment_id):
    path = out / ('jobs/tuning' if phase == 'tune' else 'models') / method
    stem = ('c%d_seed%d' % (candidate, seed)) if phase == 'tune' else ('seed%d' % seed)
    return dict(key='%s/%s/%s' % (phase, method, stem), output=str(path / stem),
                samples=str(samples), cfg=training_cfg(cfg), method=method, seed=int(seed),
                hp=hp, candidate=int(candidate), rounds=int(rounds), save_model=phase != 'tune',
                experiment_id=experiment_id)


def predictions(model_paths, samples, cfg, split):
    arrays = load_arrays(samples, cfg['model']['scaler'], splits=(split,))
    be = make_backend({'model': cfg['model']})
    pred = {}
    for method in cfg['grouped12']['methods']:
        seq = []
        for seed in cfg['train']['seeds']:
            model = be.load(model_paths[method][str(seed)])
            P = predict_cells(be, model['cell_models'], arrays[split]['X'], arrays['mn'], arrays['mx'])
            if not np.isfinite(P).all():
                raise FloatingPointError('Nonfinite %s predictions for %s seed %s' % (split, method, seed))
            seq.append(P)
        pred[method] = np.stack(seq)
    return pred, arrays[split]


def experiment(cfg, out, smoke=False):
    out = Path(out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    lock = open(out / '.run.lock', 'a+')
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise RuntimeError('Another process is already running in ' + str(out))
    try:
        return _experiment_locked(cfg, out, smoke)
    finally:
        fcntl.flock(lock, fcntl.LOCK_UN)
        lock.close()


def _experiment_locked(cfg, out, smoke):
    log('[0/6] configuration, source and data provenance')
    config_digest = digest(protocol_cfg(cfg))
    sources = source_fingerprint()
    manifest_file = out / 'run_manifest.json'
    if manifest_file.exists():
        manifest = read_json(manifest_file)
        if manifest['config_digest'] != config_digest or manifest['source_hashes'] != sources:
            raise RuntimeError('Configuration/source differs from this results directory. Use --out NEW_DIRECTORY. '
                               'Old results are never overwritten.')
        # After raw aggregation a cache is created. Compare the recorded effective cache when available.
        known = manifest.get('effective_input', manifest['initial_input'])
        current_input = input_fingerprint(cfg)
        if current_input != known:
            # If a raw-only first run was interrupted just after cache creation,
            # allow data preparation to restart, but only with unchanged raw metadata.
            raw = Path(cfg['paths']['raw_dir'])
            raw_metadata = {'mode': 'raw_metadata', 'files': [
                [p.name, p.stat().st_size, p.stat().st_mtime_ns]
                for p in sorted(raw.iterdir()) if p.is_file()]} if raw.is_dir() else None
            safe_restart = (not (out / 'data' / 'READY.json').exists()
                            and known.get('mode') == 'raw_metadata' and raw_metadata == known
                            and current_input.get('mode') == 'cache')
            if not safe_restart:
                raise RuntimeError('Input data changed. Use --out NEW_DIRECTORY.')
        import torch
        if (manifest.get('torch_version') != str(torch.__version__)
                or manifest.get('numpy_version') != str(np.__version__)
                or manifest.get('python') != platform.python_version()):
            raise RuntimeError('Python/numpy/torch version changed. Use --out NEW_DIRECTORY to avoid mixing environments.')
    else:
        existing = [p for p in out.iterdir() if p.name != '.run.lock']
        if existing:
            raise RuntimeError('Nonempty output directory without a manifest: ' + str(out))
        manifest = dict(config_digest=config_digest, source_hashes=sources,
                        initial_input=input_fingerprint(cfg), python=platform.python_version(),
                        created_at=datetime.datetime.now().astimezone().isoformat(), smoke_test=smoke,
                        experiment_id=digest([config_digest, sources])[:16])
        try:
            import torch
            manifest['torch_version'] = str(torch.__version__)
        except ImportError:
            manifest['torch_version'] = None
        manifest['numpy_version'] = str(np.__version__)
        atomic_json(manifest_file, manifest)
        with open(out / 'config_used.yaml', 'w', encoding='utf-8') as f:
            yaml.safe_dump(cfg, f, sort_keys=False, allow_unicode=True)
    if (out / 'COMPLETE.json').exists():
        if not (out / 'report.md').exists():
            raise RuntimeError('Completion marker exists but report is missing.')
        log('[already complete] ' + str(out / 'report.md'))
        return
    from .selftest import run_selftests
    run_selftests()
    data_dir = out / 'data'
    ready = data_dir / 'READY.json'
    if ready.exists():
        selected = read_json(data_dir / 'selection.json')
        sizes = read_json(data_dir / 'data_info.json')['samples_per_cell']
        if file_hash(data_dir / 'samples.npz') != read_json(ready)['samples_sha256']:
            raise RuntimeError('Prepared samples changed; refusing to resume.')
    else:
        log('[1/6] select 3 business + 9 residential traces using TRAIN only')
        selected, sizes = prepare_data(cfg, data_dir)
        manifest['effective_input'] = input_fingerprint(cfg)
        atomic_json(manifest_file, manifest)
        atomic_json(ready, {'samples_sha256': file_hash(data_dir / 'samples.npz')})
    atomic_json(out / 'topology.json', topology_description())
    log('Cells: %s; samples/cell: %s' % (selected['cells'], sizes))
    samples = data_dir / 'samples.npz'
    seeds, workers = cfg['train']['seeds'], int(cfg['train']['workers'])
    eid = manifest['experiment_id']

    log('[2/6] tune Local, full FedAvg, grouped FedAvg and all four grouped PFL methods')
    jobs = []
    candidates = {}
    for method in TRAIN_METHODS:
        algo = method.replace('grouped_', '')
        candidates[method] = cfg['pfl']['grid'][algo] if algo in cfg['pfl']['grid'] else [{}]
        rounds = cfg['train']['local_max_epochs'] if method == 'local' else cfg['train']['max_rounds']
        for ci, hp in enumerate(candidates[method]):
            for seed in seeds:
                jobs.append(make_job(out, samples, cfg, method, seed, hp, ci, rounds, 'tune', eid))
    tune_results = run_tasks(run_job, jobs, workers)
    models, tuning_rows = {}, []
    for method in TRAIN_METHODS:
        choices = []
        for ci, hp in enumerate(candidates[method]):
            results = sorted([r for r in tune_results if r['method'] == method and r['candidate'] == ci], key=lambda r: r['seed'])
            mean = np.mean([r['curve'] for r in results], axis=0)
            ix = int(np.argmin(mean))
            choices.append((float(mean[ix]), ix + 1, ci, hp))
            tuning_rows.append(dict(method=method, candidate=ci, rounds=ix + 1,
                                    val_mae_pct=float(mean[ix]) * 100, hp=str(hp)))
        score, rounds, ci, hp = min(choices, key=lambda x: (x[0], x[1], x[2]))
        models[method] = dict(rounds=rounds, candidate=ci, hp=hp, val_mae=score,
                              selection='min seed-mean validation MAE over all 12 cells')
        log('[selected] %s candidate=%d step=%d val_MAE=%.5f%%p' % (method, ci, rounds, score * 100))
        limit = cfg['train']['local_max_epochs'] if method == 'local' else cfg['train']['max_rounds']
        if method == 'local':
            models[method]['selection'] = 'Best validation epoch per cell and seed, subject to the replay limit'
        if rounds == limit and method != 'local':
            log('[note] %s selected the final allowed step; inspect validation curve before claiming convergence.' % method)
    pd.DataFrame(tuning_rows).to_csv(out / 'tuning_candidates.csv', index=False)
    atomic_json(out / 'model_selection_validation_only.json', models)

    log('[3/6] replay selected checkpoints; tune full and grouped FedAvg fine-tuning')
    refit_jobs = [make_job(out, samples, cfg, m, s, models[m]['hp'], models[m]['candidate'],
                           models[m]['rounds'], 'refit', eid) for m in TRAIN_METHODS for s in seeds]
    refit_results = run_tasks(run_job, refit_jobs, workers)
    model_paths = {m: {str(s): str(out / 'models' / m / ('seed%d.pt' % s)) for s in seeds} for m in TRAIN_METHODS}
    for m in TRAIN_METHODS:
        actual = np.mean([r['curve'][-1] for r in refit_results if r['method'] == m])
        if not np.isclose(actual, models[m]['val_mae'], rtol=1e-5, atol=1e-7):
            raise RuntimeError('Replay did not reproduce selected validation MAE: ' + m)
    ft_jobs = []
    for method, parent in FT_METHODS.items():
        for seed in seeds:
            ft_jobs.append(dict(key='finetune/%s/seed%d' % (method, seed),
                                output=str(out / 'jobs' / 'finetune' / method / ('seed%d' % seed)),
                                samples=str(samples), cfg=training_cfg(cfg), method=method, seed=seed,
                                base_model=model_paths[parent][str(seed)], experiment_id=eid))
    ft_results = run_tasks(run_ft_job, ft_jobs, workers)
    for method, parent in FT_METHODS.items():
        choices = [(float(np.mean([r['losses'][str(e)] for r in ft_results if r['method'] == method])), int(e))
                   for e in sorted(set(cfg['finetune']['epochs']))]
        loss, ep = min(choices)
        models[method] = dict(rounds=models[parent]['rounds'], hp={}, ft_epochs=ep, val_mae=loss, parent=parent,
                              selection='min seed-mean validation MAE over all 12 cells')
        model_paths[method] = {}
        for seed in seeds:
            source = out / 'jobs' / 'finetune' / method / ('seed%d_ep%d.pt' % (seed, ep))
            target = out / 'models' / method / ('seed%d.pt' % seed)
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_name(target.name + '.tmp')
            shutil.copyfile(source, tmp)
            os.replace(str(tmp), str(target))
            model_paths[method][str(seed)] = str(target)
        log('[selected] %s FT=%d val_MAE=%.5f%%p' % (method, ep, loss * 100))
    train_rows = [{k: v for k, v in r.items() if k not in ('curve', 'losses', 'signature')}
                  for r in tune_results + refit_results + ft_results]
    pd.DataFrame(train_rows).to_csv(out / 'training_jobs.csv', index=False)
    atomic_json(out / 'model_paths.json', model_paths)

    log('[4/6] validation operating points, then lock the evaluation protocol')
    val_preds, val_data = predictions(model_paths, samples, cfg, 'val')
    atomic_npz(out / 'validation_predictions.npz', actual=val_data['actual'], seeds=np.asarray(seeds), **val_preds)
    own, feasible = validation_sweep(val_preds, val_data['actual'], cfg, out)
    locked = dict(models=models, own_points=own, common_point=cfg['grouped12']['common_point'],
                  common_point_validation_feasible=feasible, seeds=seeds, cells=selected['cells'],
                  capacity_C=selected['C'], config_digest=config_digest,
                  quality_metric=cfg['grouped12']['quality_metric'],
                  quality_limit=cfg['decision']['quality_extra_unserved'],
                  note='No test predictions/metrics were computed before this selection was locked.')
    lock_path = out / 'selection_locked_before_test.json'
    if lock_path.exists() and digest(read_json(lock_path)) != digest(locked):
        raise RuntimeError('Selections differ from the locked protocol. Use a new output directory.')
    atomic_json(lock_path, locked)
    log('[5/6] TEST: evaluate all methods at fixed common and validation-selected points')
    test_preds, test_data = predictions(model_paths, samples, cfg, 'test')
    atomic_npz(out / 'test_predictions.npz', actual=test_data['actual'], seeds=np.asarray(seeds),
               dates=test_data['date'], hours=test_data['hour'], **test_preds)
    metrics, dom, summary = evaluate_test(test_preds, test_data['actual'], cfg, own, out)
    log('[6/6] report and paired dominance verdict')
    write_report(out, cfg, selected, sizes, locked, metrics, dom, summary)
    atomic_json(out / 'COMPLETE.json', dict(experiment_id=eid,
                                          finished_at=datetime.datetime.now().astimezone().isoformat(),
                                          report=str(out / 'report.md'), smoke_test=smoke))
    log('[DONE] ' + str(out / 'report.md'))


def main(argv=None):
    def terminate(signum, frame):
        raise KeyboardInterrupt('Termination requested; completed jobs remain resumable.')
    signal.signal(signal.SIGTERM, terminate)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='config/grouped12.yaml')
    parser.add_argument('--workers', type=int)
    parser.add_argument('--out', help='New results directory; existing experiment resumes only when config/source/input match.')
    parser.add_argument('--selftest', action='store_true', help='Run deterministic correctness tests only.')
    parser.add_argument('--prepare-only', action='store_true', help='Prepare/validate data only in a separate directory (no training).')
    parser.add_argument('--smoke', action='store_true', help='Wiring test only: 1 seed, 2 rounds, hidden=8, 1 layer, 1 candidate/method.')
    args = parser.parse_args(argv)
    cfg = load_config(args.config)
    if args.workers is not None:
        cfg['train']['workers'] = args.workers
    if args.smoke:
        cfg['_smoke_test'] = True
        cfg['model'].update(hidden=8, layers=1)
        cfg['train'].update(seeds=[0], max_rounds=2, local_max_epochs=2, local_epochs_E=1)
        cfg['pfl']['grid'] = {k: v[:1] for k, v in cfg['pfl']['grid'].items()}
        cfg['finetune']['epochs'] = [0, 1]
        cfg['decision']['theta_grid'] = {'start': 0.24, 'stop': 0.30, 'step': 0.06}
        cfg['decision']['rho_grid'] = [0.9]
        cfg['paths']['results_dir'] = 'results_grouped12_smoke'
    if args.out:
        cfg['paths']['results_dir'] = args.out
    validate(cfg)
    if args.selftest:
        from .selftest import run_selftests
        run_selftests()
        return
    if args.prepare_only:
        dest = Path(cfg['paths']['results_dir'] + '_prepare_only')
        if dest.exists():
            raise RuntimeError('Prepare-only output exists; use --out NEW_DIRECTORY.')
        selected, sizes = prepare_data(cfg, dest)
        atomic_json(dest / 'topology.json', topology_description())
        log('PREPARE OK: %s; %s; %s' % (dest, selected['cells'], sizes))
        return
    experiment(cfg, cfg['paths']['results_dir'], smoke=args.smoke)


if __name__ == '__main__':
    try:
        main()
    except Exception:
        log('[FAILED] Review the traceback. Rerun the same command to reuse completed jobs.')
        raise
