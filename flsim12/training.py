"""Client training and per-group model aggregation.

Keep the original cell IDs when deriving minibatch seeds. Federated methods
select one checkpoint by mean validation MAE across seeds and cells. Local
retains its best validation checkpoint separately for each cell and seed."""
import os
import time
from pathlib import Path

import numpy as np

from .milan import log
from .model import make_backend, mix_seed, predict_cells
from .pfl import (apfl_client, ditto_client, fedavg_client, fedrep_client,
                       init_personal, personal_params, pfedme_client)
from .common import atomic_json, atomic_npz, digest, read_json
from .data12 import load_arrays


def save_checkpoint(be, path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp.%d' % os.getpid())
    be.save(obj, str(tmp))
    os.replace(str(tmp), str(path))


def groups_for(method):
    return {'business': [0, 1, 2], 'residential': list(range(3, 12))} if method.startswith('grouped_') \
        else {'all': list(range(12))}


def per_cell_params(algo, globals_, personal, groups, be):
    result = [None] * 12
    for group, ids in groups.items():
        w = globals_[group]
        pp = [w] * len(ids) if algo == 'fedavg' else personal_params(algo, w, [personal[k] for k in ids], be)
        for k, state in zip(ids, pp):
            result[k] = state
    return result


def run_job(job):
    """Tune or refit one candidate/seed. Only training and validation data are read."""
    key = job['key']
    base = Path(job['output'])
    status = base.with_suffix('.json')
    signature = digest({k: v for k, v in job.items() if k not in ('output',)})
    if status.exists():
        old = read_json(status)
        required = [base.with_suffix('.npz')]
        if job.get('save_model'):
            required.append(base.with_suffix('.pt'))
        if old.get('signature') == signature and all(p.exists() for p in required):
            log('[resume] ' + key)
            return old
        raise RuntimeError('Stale/incomplete job output: %s. Use a new results directory or remove only this job output.' % status)
    log('[train] ' + key)
    cfg = job['cfg']
    data = load_arrays(job['samples'], cfg['model']['scaler'])
    tr, va = data['train'], data['val']
    X, Y = tr['X'], tr['y']
    actual = va['actual']
    be = make_backend({'model': cfg['model']})
    seed = int(job['seed'])
    method = job['method']
    algo = method.replace('grouped_', '')
    hp = dict(lr=float(cfg['train']['lr']), batch=int(cfg['train']['batch_size']),
              E=int(cfg['train']['local_epochs_E']), alpha_lr=float(cfg['pfl']['alpha_lr']),
              inner_steps=int(cfg['pfl']['inner_steps']))
    hp.update(job.get('hp', {}))
    rounds = int(job['rounds'])
    w0 = be.init_state(seed)
    groups = groups_for(method)
    globals_ = {g: w0 for g in groups}
    personal = init_personal(algo, w0, 12, hp, be) if algo != 'local' else [w0 for _ in range(12)]
    cell_states = list(personal) if algo == 'local' else None
    curve, cell_curve, raw_curve = [], [], []
    local_best = [None] * 12
    local_best_epochs = [0] * 12
    local_best_mae = np.full(12, np.inf)
    local_best_pred = np.zeros_like(actual)
    gradient_batches = 0
    batches = (len(X) + hp['batch'] - 1) // hp['batch']
    start = time.monotonic()
    for r in range(1, rounds + 1):
        if algo == 'local':
            for k in range(12):
                cell_states[k] = be.train(cell_states[k], X[:, k], Y[:, k], 1, hp['batch'], hp['lr'],
                                          [mix_seed(seed, k, r, 0)])
                gradient_batches += batches
        else:
            for g, ids in groups.items():
                w = globals_[g]
                updated = []
                for k in ids:
                    sw = [mix_seed(seed, k, r, e) for e in range(hp['E'])]
                    Xk, yk = X[:, k], Y[:, k]
                    if algo == 'fedavg':
                        wk = fedavg_client(be, w, Xk, yk, hp, sw)
                        steps = hp['E']
                    elif algo == 'apfl':
                        v, a = personal[k]
                        wk, v, a = apfl_client(be, w, v, a, Xk, yk, hp, sw)
                        personal[k] = (v, a)
                        steps = 2 * hp['E']
                    elif algo == 'ditto':
                        sv = [mix_seed(seed, k, r, 1000 + e) for e in range(hp['E'])]
                        wk, personal[k] = ditto_client(be, w, personal[k], Xk, yk, hp, sw, sv)
                        steps = 2 * hp['E']
                    elif algo == 'fedrep':
                        sh = [mix_seed(seed, k, r, 2000 + e) for e in range(int(hp['head_epochs']))]
                        wk, personal[k] = fedrep_client(be, w, personal[k], Xk, yk, hp, sh, sw)
                        steps = int(hp['head_epochs']) + hp['E']
                    elif algo == 'pfedme':
                        wk, personal[k] = pfedme_client(be, w, Xk, yk, hp, sw)
                        steps = hp['inner_steps'] * hp['E']
                    else:
                        raise ValueError('Unknown algorithm: ' + algo)
                    gradient_batches += steps * batches
                    updated.append(wk)
                if algo == 'fedrep':
                    # Only representation parameters are sent to the group aggregator.
                    heads = set(be.head_keys)
                    bodies = [{name: value for name, value in st.items() if name not in heads} for st in updated]
                    new_w = be.average(bodies, [len(X)] * len(ids))
                    new_w.update({name: w0[name] for name in heads})  # unused placeholders
                else:
                    new_w = be.average(updated, [len(X)] * len(ids))
                globals_[g] = new_w
            cell_states = per_cell_params(algo, globals_, personal, groups, be)
        pred = predict_cells(be, cell_states, va['X'], data['mn'], data['mx'])
        errors = np.abs(pred - actual)
        if not np.isfinite(errors).all():
            raise FloatingPointError('Nonfinite predictions in %s at step %d' % (key, r))
        raw_curve.append(float(errors.mean()))
        if algo == 'local':
            # Track the best validation epoch independently for each cell and seed.
            current = errors.mean(axis=0)
            for k in range(12):
                if current[k] < local_best_mae[k] - 1e-12:
                    local_best_mae[k] = current[k]
                    local_best[k] = cell_states[k]
                    local_best_epochs[k] = r
                    local_best_pred[:, k] = pred[:, k]
            pred = local_best_pred.copy()
            errors = np.abs(pred - actual)
        curve.append(float(errors.mean()))
        cell_curve.append(errors.mean(axis=0).tolist())
        if r % 25 == 0 or r == rounds:
            log('[progress] %s %d/%d val_MAE=%.5f%%p' % (key, r, rounds, curve[-1] * 100))
    metadata = dict(key=key, method=method, seed=seed, hp=job.get('hp', {}), rounds=rounds,
                    candidate=int(job.get('candidate', 0)), signature=signature, curve=curve,
                    gradient_batches=gradient_batches, seconds=time.monotonic() - start)
    if algo == 'local':
        metadata['best_epochs'] = local_best_epochs
    if job.get('save_model'):
        if algo == 'local':
            cell_states = local_best
        state = dict(format_version=1, method=method, seed=seed, round=rounds, hp=hp,
                     groups=groups, global_models=globals_ if algo != 'local' else {},
                     cell_models=cell_states, personal_state=cell_states if algo == 'local' else personal,
                     scaler_min=data['mn'].tolist(), scaler_max=data['mx'].tolist(),
                     local_best_epochs=local_best_epochs if algo == 'local' else [])
        save_checkpoint(be, base.with_suffix('.pt'), state)
    atomic_npz(base.with_suffix('.npz'), curve=np.asarray(curve), raw_curve=np.asarray(raw_curve), cell_curve=np.asarray(cell_curve), val_pred=pred)
    atomic_json(status, metadata)  # completion marker is written LAST
    return metadata


def run_ft_job(job):
    """Train the selected FedAvg checkpoint up to max FT epochs; save each candidate."""
    base = Path(job['output'])
    status = base.with_suffix('.json')
    signature = digest({k: v for k, v in job.items() if k not in ('output',)})
    epochs = sorted(set(int(x) for x in job['cfg']['finetune']['epochs']))
    if status.exists():
        old = read_json(status)
        paths = [base.with_name(base.name + '_ep%d.pt' % e) for e in epochs]
        if old.get('signature') == signature and all(p.exists() for p in paths) and base.with_suffix('.npz').exists():
            log('[resume] ' + job['key'])
            return old
        raise RuntimeError('Incomplete/stale FT job: %s' % status)
    log('[finetune] ' + job['key'])
    cfg = job['cfg']
    data = load_arrays(job['samples'], cfg['model']['scaler'])
    be = make_backend({'model': cfg['model']})
    original = be.load(job['base_model'])
    cell_states = original['cell_models']
    val_preds, losses = {}, {}
    start = time.monotonic()
    for ep in range(max(epochs) + 1):
        if ep:
            for k in range(12):
                cell_states[k] = be.train(cell_states[k], data['train']['X'][:, k], data['train']['y'][:, k],
                                          1, int(cfg['train']['batch_size']), float(cfg['finetune']['lr']),
                                          [mix_seed(job['seed'], k, 100000 + ep, 0)])
        if ep in epochs:
            pred = predict_cells(be, cell_states, data['val']['X'], data['mn'], data['mx'])
            if not np.isfinite(pred).all():
                raise FloatingPointError('Nonfinite fine-tuning output.')
            val_preds['ep%d' % ep] = pred
            losses[str(ep)] = float(np.abs(pred - data['val']['actual']).mean())
            obj = dict(original)
            obj.update(method=job['method'], finetune_epochs=ep, cell_models=list(cell_states))
            save_checkpoint(be, base.with_name(base.name + '_ep%d.pt' % ep), obj)
    meta = dict(key=job['key'], method=job['method'], seed=job['seed'], losses=losses,
                signature=signature, seconds=time.monotonic() - start)
    atomic_npz(base.with_suffix('.npz'), **val_preds)
    atomic_json(status, meta)
    return meta


def run_tasks(fn, jobs, workers):
    """Spawned workers, bounded concurrency, task-level resume and progress logging."""
    if not jobs:
        return []
    if workers <= 1:
        return sorted([fn(j) for j in jobs], key=lambda r: r['key'])
    import multiprocessing as mp
    results = []
    with mp.get_context('spawn').Pool(min(workers, len(jobs))) as pool:
        for result in pool.imap_unordered(fn, jobs, chunksize=1):
            results.append(result)
            log('[completed] %d/%d %s' % (len(results), len(jobs), result['key']))
    return sorted(results, key=lambda r: r['key'])
