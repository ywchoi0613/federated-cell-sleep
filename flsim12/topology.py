"""Twelve-cell hexagonal layout, sleep decisions and energy accounting.

The grid evaluator shares transfer calculations across threshold pairs."""
from itertools import combinations
import math

import numpy as np

POWER = {"n_trx": 6, "p0": 130.0, "delta_p": 4.7, "p_max": 20.0, "p_sleep": 75.0}

EPS = 1e-9
DIRECTIONS = ((1, 0), (1, -1), (0, -1), (-1, 0), (-1, 1), (0, 1))
BUSINESS = ((0, 0), (1, 0), (0, 1))


def layout12():
    core = set(BUSINESS)
    ring = {(q + dq, r + dr) for q, r in core for dq, dr in DIRECTIONS} - core
    # Deterministic clockwise order around the business triangle.
    def angle(p):
        q, r = p
        return math.atan2(1.5 * (r - 1.0 / 3), math.sqrt(3) * (q - 1.0 / 3 + (r - 1.0 / 3) / 2))
    coords = list(BUSINESS) + sorted(ring, key=angle)
    if len(coords) != 12:
        raise AssertionError('Expected 3 inner + 9 outer cells.')
    pos = {c: i for i, c in enumerate(coords)}
    neighbors = tuple(tuple(sorted(pos[(q + dq, r + dr)] for dq, dr in DIRECTIONS
                                   if (q + dq, r + dr) in pos)) for q, r in coords)
    return coords, neighbors


def topology_description():
    coords, nbs = layout12()
    return {'n_cells': 12, 'groups': {'business': [0, 1, 2], 'residential': list(range(3, 12))},
            'cells': [{'cell': 'RU%d' % i, 'axial': list(c),
                       'group': 'business' if i < 3 else 'residential',
                       'neighbors': ['RU%d' % j for j in nbs[i]]} for i, c in enumerate(coords)],
            'maximum_on_off_combinations': 4096,
            'note': 'Logical hexagonal adjacency, not geographic Milan grid adjacency.'}


class Coordinator:
    def __init__(self, neighbors=None):
        self.neighbors = tuple(tuple(x) for x in (layout12()[1] if neighbors is None else neighbors))
        self.K = len(self.neighbors)
        self.A = np.zeros((self.K, self.K))
        for i, ns in enumerate(self.neighbors):
            if i in ns or len(set(ns)) != len(ns):
                raise ValueError('Invalid adjacency.')
            for j in ns:
                if not 0 <= j < self.K or i not in self.neighbors[j]:
                    raise ValueError('Adjacency must be symmetric.')
                self.A[i, j] = 1
        self.tb = self._table()

    def _table(self):
        rows = []
        for mask in range(1 << self.K):
            off = [i for i in range(self.K) if (mask >> i) & 1]
            share = np.zeros((self.K, self.K))
            valid = True
            for i in off:
                nb = [j for j in self.neighbors[i] if not ((mask >> j) & 1)]
                if not nb:
                    valid = False
                    break
                for j in nb:
                    share[j, i] = 1.0 / len(nb)
            if valid:
                on = tuple(i for i in range(self.K) if not ((mask >> i) & 1))
                rows.append((mask, share, on))
        ranks = np.empty(len(rows), dtype=np.int64)
        ranks[sorted(range(len(rows)), key=lambda i: rows[i][2])] = np.arange(len(rows))
        off = np.asarray([[bool((r[0] >> i) & 1) for i in range(self.K)] for r in rows])
        return dict(share=np.stack([r[1] for r in rows]), off=off, on=~off,
                    size=off.sum(axis=1), rank=ranks)

    def decide(self, pred, theta, rho, propose=None):
        """Scalar reference for one hour. Cells with missing forecasts stay active."""
        if len(pred) != self.K:
            raise ValueError('Prediction length mismatch.')
        reported = [p is not None for p in pred]
        eff = [float(p) if p is not None else float(rho) for p in pred]
        prop = [reported[i] and eff[i] <= theta + EPS and (propose is None or propose[i])
                for i in range(self.K)]
        room = [max(0, rho - eff[i]) for i in range(self.K)]
        cand = [i for i in range(self.K) if prop[i]]
        for n in range(len(cand), -1, -1):
            best = None
            for off in combinations(cand, n):
                off = set(off)
                recv = [0.0] * self.K
                ok = True
                for i in off:
                    nb = [j for j in self.neighbors[i] if j not in off]
                    if not nb:
                        ok = False
                        break
                    for j in nb:
                        recv[j] += eff[i] / len(nb)
                if not ok:
                    continue
                on = tuple(i for i in range(self.K) if i not in off)
                if any(recv[i] > room[i] + EPS for i in on):
                    continue
                loads = [eff[i] + recv[i] for i in on if reported[i]]
                key = (round(max(loads), 9) if loads else 0.0, on)
                if best is None or key < best[0]:
                    best = (key, on)
            if best is not None:
                return np.asarray([int(i in best[1]) for i in range(self.K)], dtype=np.int8)
        raise RuntimeError('Always-on must be feasible.')

    def grid(self, pred, points, chunk=32):
        """Return {(theta,rho): states[T,K]}; bounded-memory reuse across grid points."""
        P = np.asarray(pred, dtype=float)
        if P.ndim != 2 or P.shape[1] != self.K or not np.isfinite(P).all() or np.any(P < 0):
            raise ValueError('Predictions must be finite, nonnegative (T,K).')
        points = sorted(set((float(t), float(r)) for t, r in points))
        out = {p: np.ones(P.shape, dtype=np.int8) for p in points}
        tb = self.tb
        rhos = sorted(set(p[1] for p in points))
        for start in range(0, len(P), max(1, int(chunk))):
            X = P[start:start + max(1, int(chunk))]
            recv = np.einsum('mjk,tk->tmj', tb['share'], X, optimize=False)
            maxload = np.round(np.where(tb['on'][None], X[:, None] + recv, -np.inf).max(axis=2), 9)
            needed_theta = np.where(tb['off'][None], X[:, None], -np.inf).max(axis=2)
            for rho in rhos:
                room = np.maximum(0.0, rho - X)
                fits = ((recv <= room[:, None] + EPS) | tb['off'][None]).all(axis=2)
                for theta, r in points:
                    if r != rho:
                        continue
                    feasible = fits & (needed_theta <= theta + EPS)
                    maxsleep = np.where(feasible, tb['size'][None], -1).max(axis=1)
                    if np.any(maxsleep < 0):
                        raise RuntimeError('No feasible state.')
                    good = feasible & (tb['size'][None] == maxsleep[:, None])
                    load_min = np.where(good, maxload, np.inf).min(axis=1)
                    good &= maxload == load_min[:, None]
                    pick = np.where(good, tb['rank'][None], len(tb['rank']) + 1).argmin(axis=1)
                    out[(theta, rho)][start:start + len(X)] = tb['on'][pick].astype(np.int8)
        return out

    def simulate(self, actual, state):
        actual = np.asarray(actual, float)
        on = np.asarray(state, float)
        if actual.shape != on.shape or actual.ndim != 2 or actual.shape[1] != self.K:
            raise ValueError('Actual/state shape mismatch.')
        if not np.isfinite(actual).all() or np.any(actual < 0) or not np.isin(on, (0, 1)).all():
            raise ValueError('Invalid actual loads or binary states.')
        off = 1 - on
        n = on @ self.A.T
        share = np.where((off > 0) & (n > 0), actual / np.where(n > 0, n, 1), 0)
        rho = np.where(on > 0, actual + share @ self.A, 0)
        unserved = np.maximum(0, rho - 1).sum(axis=1) + np.where((off > 0) & (n == 0), actual, 0).sum(axis=1)
        p = POWER
        pon = p['n_trx'] * (p['p0'] + p['delta_p'] * p['p_max'] * np.clip(rho, 0, 1))
        return dict(energy_wh=np.where(on > 0, pon, p['n_trx'] * p['p_sleep']).sum(axis=1),
                    unserved=unserved, total=actual.sum(axis=1), rho=rho, num_sleep=off.sum(axis=1))

    def metrics(self, actual, state):
        sim = self.simulate(actual, state)
        base = self.simulate(actual, np.ones_like(state))
        total = float(sim['total'].sum())
        E, E0 = float(sim['energy_wh'].sum()), float(base['energy_wh'].sum())
        U, U0 = float(sim['unserved'].sum()), float(base['unserved'].sum())
        if total <= 0:
            raise ValueError('Total actual traffic must be positive.')
        return dict(energy_kwh=E / 1000, baseline_energy_kwh=E0 / 1000,
                    saving=1 - E / E0, unserved_ratio=U / total, extra_unserved=(U - U0) / total,
                    energy_efficiency=(total - U) / (E / 1000),
                    sleep_cell_hours=float(sim['num_sleep'].sum()))
