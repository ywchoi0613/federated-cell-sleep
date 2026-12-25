"""Prepare hourly Milan Internet activity and build weekday forecast samples.

Sum country records within each ten-minute interval and aggregate by hour.
Weekends are omitted, so the day before Monday is Friday.
"""
import datetime as dt
import gzip
import io
import os
import re
import time
import zipfile

import numpy as np
import pandas as pd

N_SQUARES = 10000
DATE_RE = re.compile(r"(20\d\d)[-_](\d\d)[-_](\d\d)")
HOUR_NS = 3600 * 10 ** 9


def log(msg):
    print(time.strftime("%Y-%m-%d %H:%M:%S"), msg, flush=True)


def as_date(x):
    if isinstance(x, dt.date):
        return x
    return dt.date.fromisoformat(str(x))


def date_range(a, b):
    a, b = as_date(a), as_date(b)
    return [a + dt.timedelta(days=i) for i in range((b - a).days + 1)]


def file_date(name):
    m = DATE_RE.search(os.path.basename(name))
    if not m:
        return None
    try:
        return dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
    except ValueError:
        return None


def ensure_raw(cfg):
    """Check that each required date has a local data file."""
    raw_dir = cfg["paths"]["raw_dir"]
    d = cfg["download"]
    need = set(date_range(d["first_day"], d["last_day"]))
    have = {file_date(f) for f in os.listdir(raw_dir)
            if not f.endswith(".part") and os.path.isfile(os.path.join(raw_dir, f))}
    missing = sorted(need - have)
    if missing:
        raise RuntimeError("Missing dates %s. Place dated daily files under %s."
                           % ([str(x) for x in missing[:5]], raw_dir))
    log("Found all %d daily files in %s." % (len(need), raw_dir))


def _members(path):
    """Return names and openers for plain files, gzip files and ZIP members."""
    low = path.lower()
    if low.endswith(".zip"):
        with zipfile.ZipFile(path) as zf:
            names = [n for n in zf.namelist() if not n.endswith("/")]

        def opener(n):
            return lambda: io.TextIOWrapper(zipfile.ZipFile(path).open(n), encoding="utf-8",
                                            errors="replace")

        return [(n, opener(n)) for n in names]
    if low.endswith(".gz"):
        return [(path, lambda: gzip.open(path, "rt", encoding="utf-8", errors="replace"))]
    return [(path, lambda: open(path, "r", encoding="utf-8", errors="replace"))]


def _layout(first_line):
    """Identify the delimiter, header and columns for square, time and Internet activity."""
    sep = "\t" if "\t" in first_line else ","
    tok = [t.strip().strip('"').lower() for t in first_line.rstrip("\n").split(sep)]
    try:
        float(tok[0])
        return sep, False, (0, 1, 7)  # Square ID, UTC milliseconds, country, SMS in/out, calls in/out, Internet
    except ValueError:
        pass
    if all(re.fullmatch(r"v\d+", t) for t in tok if t):
        return sep, True, (0, 1, 7)  # Dataverse tabular files may use generic headers V1 through V8.

    def find(keys):
        for i, t in enumerate(tok):
            if any(k in t for k in keys):
                return i
        raise ValueError("Missing column matching %s in %s" % (keys, tok))

    return sep, True, (find(["square", "cellid", "cell_id", "gridid"]),
                       find(["time", "datetime"]), find(["internet"]))


def aggregate_hourly(cfg):
    """Build and cache a matrix of hourly Internet activity by grid square."""
    paths = cfg["paths"]
    os.makedirs(paths["cache_dir"], exist_ok=True)
    out = os.path.join(paths["cache_dir"], "hourly_all.npz")
    dcfg = cfg["data"]
    start, end = as_date(dcfg["calendar_start"]), as_date(dcfg["calendar_end"])
    n_hours = ((end - start).days + 1) * 24
    if os.path.exists(out):
        z = np.load(out, allow_pickle=False)
        if str(z["start"]) == str(start) and int(z["n_hours"]) == n_hours:
            log("Using the hourly cache at %s" % out)
            return z["H"].astype(np.float64), z["missing"]
    ensure_raw(cfg)
    tz = dcfg["timezone"]
    start_ns = pd.Timestamp(str(start), tz=tz).value
    acc = np.zeros(n_hours * N_SQUARES)
    rows = np.zeros(n_hours)
    files = sorted(f for f in os.listdir(paths["raw_dir"])
                   if file_date(f) is not None and not f.endswith(".part"))
    want = set(date_range(cfg["download"]["first_day"], cfg["download"]["last_day"]))
    files = [f for f in files if file_date(f) in want]
    if not files:
        raise RuntimeError("No matching daily files found in %s" % paths["raw_dir"])
    for fi, fname in enumerate(files):
        t0 = time.time()
        nrow = 0
        for mname, opener in _members(os.path.join(paths["raw_dir"], fname)):
            with opener() as fh:
                first = fh.readline()
            if not first.strip():
                continue
            sep, header, (i_sq, i_t, i_net) = _layout(first)
            cols = sorted({i_sq, i_t, i_net})
            role = {i_sq: "sq", i_t: "t", i_net: "net"}
            with opener() as fh:
                reader = pd.read_csv(fh, sep=sep, header=0 if header else None, usecols=cols,
                                     chunksize=2_000_000, low_memory=True)
                for chunk in reader:
                    chunk.columns = [role[c] for c in cols]
                    sq = pd.to_numeric(chunk["sq"], errors="coerce").to_numpy()
                    net = pd.to_numeric(chunk["net"], errors="coerce").fillna(0.0).to_numpy()
                    traw = chunk["t"]
                    tnum = pd.to_numeric(traw, errors="coerce")
                    if tnum.notna().mean() > 0.99:
                        t_ns = tnum.to_numpy(dtype=np.float64) * 1e6  # Milliseconds since the Unix epoch
                    else:  # Interpret text timestamps in local time.
                        loc = pd.to_datetime(traw, errors="coerce").dt.tz_localize(tz)
                        delta = loc - pd.Timestamp("1970-01-01", tz="UTC")
                        t_ns = (delta / pd.Timedelta(1, "ns")).to_numpy(dtype=np.float64)
                    hidx = np.floor((t_ns - start_ns) / HOUR_NS)
                    ok = (~np.isnan(sq)) & (~np.isnan(hidx)) & (hidx >= 0) & (hidx < n_hours) \
                        & (sq >= 1) & (sq <= N_SQUARES)
                    h = hidx[ok].astype(np.int64)
                    s = sq[ok].astype(np.int64) - 1
                    acc += np.bincount(h * N_SQUARES + s, weights=net[ok],
                                       minlength=n_hours * N_SQUARES)
                    rows += np.bincount(h, minlength=n_hours)
                    nrow += len(chunk)
        log("  Aggregated [%d/%d] %s (%d rows in %.0f seconds)" % (fi + 1, len(files), fname, nrow, time.time() - t0))
    H = acc.reshape(n_hours, N_SQUARES)
    missing = _find_missing(H, rows, dcfg["outage_ratio"])
    if len(missing):
        log("  Interpolating %d missing or incomplete hours" % len(missing))
        H = _interpolate(H, missing)
    np.savez_compressed(out, H=H.astype(np.float32), missing=np.asarray(missing, dtype=np.int64),
                        start=str(start), n_hours=n_hours)
    return H, np.asarray(missing, dtype=np.int64)


def _find_missing(H, rows, ratio):
    total = H.sum(axis=1)
    n = len(total)
    miss = rows == 0
    for h in range(24):
        idx = np.arange(h, n, 24)
        ok = idx[~miss[idx]]
        if len(ok) == 0:
            continue
        med = np.median(total[ok])
        miss[idx] |= total[idx] < ratio * med
    return np.flatnonzero(miss)


def _interpolate(H, missing):
    H = H.copy()
    good = np.setdiff1d(np.arange(H.shape[0]), missing)
    if len(good) == 0:
        raise RuntimeError("All hours are missing.")
    for m in missing:
        prev = good[good < m]
        nxt = good[good > m]
        if len(prev) and len(nxt):
            a, b = prev[-1], nxt[0]
            w = (m - a) / float(b - a)
            H[m] = (1 - w) * H[a] + w * H[b]
        else:
            H[m] = H[prev[-1]] if len(prev) else H[nxt[0]]
    return H


# ---------------------------------------------------------------------------
# Training-period statistics for the business and residential groups
# ---------------------------------------------------------------------------
def calendar(cfg):
    dcfg = cfg["data"]
    days = date_range(dcfg["calendar_start"], dcfg["calendar_end"])
    hol = {as_date(x) for x in dcfg.get("holidays", [])}
    return days, hol


def square_stats(H, cfg):
    days, hol = calendar(cfg)
    s = cfg["selection"]
    tr0, tr1 = (as_date(x) for x in cfg["data"]["train"])
    wd = [i for i, d in enumerate(days) if tr0 <= d <= tr1 and d.weekday() < 5 and d not in hol]
    we = [i for i, d in enumerate(days) if tr0 <= d <= tr1 and d.weekday() >= 5]
    D = H.reshape(len(days), 24, -1)
    prof_wd = D[wd].mean(axis=0)  # (24, N)
    prof_we = D[we].mean(axis=0) if we else prof_wd
    dh0, dh1 = s["day_hours"]
    eh0, eh1 = s["eve_hours"]
    eps = 1e-9
    st = pd.DataFrame({
        "square": np.arange(1, H.shape[1] + 1),
        "wd_mean": D[wd].mean(axis=(0, 1)),
        "wd_max": D[wd].max(axis=(0, 1)),
        "wd_day": prof_wd[dh0:dh1].mean(axis=0),
        "wd_eve": prof_wd[eh0:eh1].mean(axis=0),
        "we_day": prof_we[dh0:dh1].mean(axis=0),
        "peak_hour": prof_wd.argmax(axis=0),
    })
    st["day_eve"] = st["wd_day"] / (st["wd_eve"] + eps)
    st["eve_day"] = st["wd_eve"] / (st["wd_day"] + eps)
    st["weekend_ratio"] = st["we_day"] / (st["wd_day"] + eps)
    return st, wd


def candidates(st, s):
    """Apply the configured activity and peak-hour thresholds to training data."""
    b, r = s["business"], s["residential"]
    floor = st.loc[st["wd_mean"] > 0, "wd_mean"].quantile(s["level_quantile"])
    lv = st[st["wd_mean"] >= floor]
    b_de, b_we = b["min_day_eve_ratio"], b["max_weekend_ratio"]
    r_ed, r_we = r["min_eve_day_ratio"], r["min_weekend_ratio"]
    bus = lv[(lv["peak_hour"] >= b["peak_hours"][0]) & (lv["peak_hour"] <= b["peak_hours"][1])
             & (lv["day_eve"] >= b_de) & (lv["weekend_ratio"] <= b_we)].copy()
    res = lv[(lv["peak_hour"] >= r["peak_hours"][0]) & (lv["peak_hour"] <= r["peak_hours"][1])
             & (lv["eve_day"] >= r_ed) & (lv["weekend_ratio"] >= r_we)].copy()
    return bus, res


def standardized_traces(H, cfg, wd_days, ids):
    """Standardize each training trace so its mean product gives the correlation."""
    days, _ = calendar(cfg)
    X = H.reshape(len(days), 24, -1)[wd_days][:, :, [int(c) - 1 for c in ids]].reshape(-1, len(ids))
    X = X - X.mean(axis=0)
    sd = X.std(axis=0)
    Z = X / np.where(sd > 0, sd, np.inf)  # Give constant traces zero pairwise correlation.
    return {int(c): Z[:, k] for k, c in enumerate(ids)}


def build_series(H, sel, cfg):
    days, hol = calendar(cfg)
    wd = [i for i, d in enumerate(days) if d.weekday() < 5 and d not in hol]
    dates = [days[i] for i in wd]
    D = H.reshape(len(days), 24, -1)
    L = D[wd][:, :, [c - 1 for c in sel["cells"]]].reshape(-1, len(sel["cells"])) / sel["C"]
    return {"dates": dates, "L": L, "cells": sel["cells"], "C": sel["C"]}


def make_samples(series, cfg):
    """Build time-ordered features from daily lags and the most recent hours."""
    m = cfg["model"]
    nc, npd = int(m["closeness"]), int(m["period"])
    lags = [24 * k for k in range(npd, 0, -1)] + list(range(nc, 0, -1))  # 72, 48, 24, 3, 2, 1
    L = series["L"]
    dates = series["dates"]
    T = L.shape[0]
    hour_date = np.repeat(np.array(dates, dtype=object), 24)
    first = max(lags)
    out = {}
    for split in ("train", "val", "test"):
        a, b = (as_date(x) for x in cfg["data"][split])
        t_idx = np.array([t for t in range(first, T) if a <= hour_date[t] <= b], dtype=np.int64)
        X = np.stack([L[t_idx - lag] for lag in lags], axis=-1)  # (samples, cells, lags)
        out[split] = {"t": t_idx, "X": X, "y": L[t_idx], "date": hour_date[t_idx],
                      "hour": t_idx % 24}
    a, b = (as_date(x) for x in cfg["data"]["train"])
    tr_hours = np.array([a <= d <= b for d in hour_date])
    mn = L[tr_hours].min(axis=0)
    mx = L[tr_hours].max(axis=0)
    out["scaler"] = {"min": mn, "max": mx}
    out["lags"] = lags
    return out
