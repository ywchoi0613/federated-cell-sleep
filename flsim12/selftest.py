"""Check the twelve-cell scheduler, client updates, group isolation and job reuse."""
import tempfile
from pathlib import Path

import numpy as np

from .milan import log
from .model import make_backend, mix_seed, predict_cells
from .pfl import fedavg_client
from .common import atomic_npz
from .topology import Coordinator, layout12
from .training import run_job


def assert_close(a, b, atol=1e-10):
    if not np.allclose(a, b, atol=atol, rtol=1e-7):
        raise AssertionError('Values differ; max error=%g' % np.max(np.abs(np.asarray(a) - np.asarray(b))))


def run_selftests():
    log('[selftest] twelve-cell scheduling, energy, local checkpoints and group isolation')
    coords, nbs = layout12()
    assert len(coords) == 12 and len(set(coords)) == 12
    assert all(len(nbs[i]) == 6 for i in range(3))
    assert all(j in nbs[i] for i in range(3) for j in range(3) if i != j)
    assert all(sum(j >= 3 for j in nbs[i]) == 2 for i in range(3, 12))
    assert sum(map(len, nbs)) // 2 == 24
    rng = np.random.RandomState(981)
    co = Coordinator()
    P = np.vstack([rng.uniform(0, 1.2, (18, 12)), np.zeros(12), np.full(12, 0.1),
                   np.full(12, 0.24), np.full(12, 0.9)])
    points = [(0.1, 0.7), (0.24, 0.9), (0.3, 0.8), (1.2, 0.9)]
    batch = co.grid(P, points, chunk=8)
    for theta, rho in points:
        reference = np.stack([co.decide(p.tolist(), theta, rho) for p in P])
        assert np.array_equal(batch[(theta, rho)], reference)
    assert co.decide([None] * 12, 0.24, 0.9).all()

    # RU4 transfers 0.12 equally to RU0, RU3 and RU5 in the README example.
    loads = np.full((1, 12), 0.30)
    loads[0, 4] = 0.12
    loads[0, 5] = 0.85
    state = co.decide(loads[0], 0.24, 0.90)[None, :]
    assert state.sum() == 11 and not state[0, 4]
    sim = co.simulate(loads, state)
    assert_close(sim['rho'][0, [0, 3, 4, 5]], [0.34, 0.34, 0.0, 0.89])
    m = co.metrics(loads, state)
    assert_close(m['unserved_ratio'], 0)
    assert_close(m['energy_kwh'], (11 * 780 + 450 + 564 * loads.sum()) / 1000)
    assert_close(m['baseline_energy_kwh'] - m['energy_kwh'], 0.33)
    loads[0, 5] = 0.88
    assert co.decide(loads[0], 0.24, 0.90).all()
    assert_close(co.simulate(loads, np.zeros_like(loads))['unserved'], loads.sum(axis=1))

    cfg = dict(model=dict(backend='torch_lstm', hidden=4, layers=1, closeness=3, period=3,
                          optimizer='adam', scaler='per_cell_minmax'),
               train=dict(lr=0.001, batch_size=4, local_epochs_E=1),
               pfl=dict(alpha_lr=0.1, inner_steps=2), finetune=dict(epochs=[0, 1], lr=0.0001))
    X = rng.uniform(0.05, 0.8, (8, 12, 6))
    V = rng.uniform(0.05, 0.8, (5, 12, 6))
    Y, Q = 0.4 * X[:, :, -1] + 0.1, 0.4 * V[:, :, -1] + 0.1
    hps = {'fedavg': {}, 'apfl': {'alpha0': 0.5}, 'ditto': {'lam': 0.1},
           'fedrep': {'head_epochs': 1}, 'pfedme': {'lam': 1.0}}
    with tempfile.TemporaryDirectory(prefix='flsim12_selftest_') as tmp:
        tmp = Path(tmp)
        arrays = dict(train_X=X, train_y=Y, train_date=np.array(['2013-11-07'] * len(X)),
                      train_hour=np.arange(len(X)), val_X=V, val_y=Q,
                      val_date=np.array(['2013-12-02'] * len(V)), val_hour=np.arange(len(V)),
                      scaler_min=np.zeros(12), scaler_max=np.ones(12))
        samples = tmp / 'samples.npz'
        atomic_npz(samples, **arrays)  # deliberately NO test split
        changed = dict(arrays)
        changed['train_X'] = X.copy()
        changed['train_y'] = Y.copy()
        changed['train_X'][:, :3] *= 0.2
        changed['train_y'][:, :3] += 0.7
        changed_path = tmp / 'changed.npz'
        atomic_npz(changed_path, **changed)
        be = make_backend({'model': cfg['model']})
        local = dict(key='selftest_local', output=str(tmp / 'local'), samples=str(samples), cfg=cfg,
                     method='local', seed=7, hp={}, candidate=0, rounds=3, save_model=True)
        result = run_job(local)
        saved = be.load(str(tmp / 'local.pt'))
        assert len(saved['cell_models']) == 12
        assert saved['local_best_epochs'] == result['best_epochs']
        assert all(1 <= epoch <= 3 for epoch in result['best_epochs'])
        with np.load(tmp / 'local.npz') as curves:
            assert np.all(np.diff(curves['cell_curve'], axis=0) <= 1e-12)
            pred = predict_cells(be, saved['cell_models'], V, np.zeros(12), np.ones(12))
            assert_close(pred, curves['val_pred'])
            assert_close(np.abs(pred - Q).mean(axis=0), curves['cell_curve'][-1])

        # Perturb only business clients. Each residential model must stay identical.
        for algo, extra in hps.items():
            grouped = dict(local, method='grouped_' + algo, key='selftest_grouped_' + algo,
                           output=str(tmp / ('grouped_' + algo)), hp=extra, rounds=2)
            first = run_job(grouped)
            run_job(dict(grouped, output=str(tmp / ('changed_' + algo)), samples=str(changed_path),
                         key='selftest_changed_' + algo))
            a = be.load(str(tmp / ('grouped_' + algo + '.pt')))
            b = be.load(str(tmp / ('changed_' + algo + '.pt')))
            assert any(be.max_abs_diff(a['cell_models'][k], b['cell_models'][k]) > 0 for k in range(3))
            for k in range(3, 12):
                assert be.max_abs_diff(a['cell_models'][k], b['cell_models'][k]) < 1e-12
            assert run_job(grouped)['signature'] == first['signature']

    # Cross-check the client implementation against a PyTorch Adam step sequence.
    state = be.init_state(19)
    seeds = [mix_seed(19, 0, 1, 0)]
    hp = {'lr': 0.001, 'batch': 4}
    a = be.train(state, X[:, 0], Y[:, 0], 1, 4, 0.001, seeds)
    b = fedavg_client(be, state, X[:, 0], Y[:, 0], hp, seeds)
    assert be.max_abs_diff(a, b) < 1e-6
    log('[selftest] PASS')
