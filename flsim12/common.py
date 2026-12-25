"""Small, Python 3.8-compatible I/O helpers."""
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import yaml


def json_default(x):
    if isinstance(x, np.ndarray):
        return x.tolist()
    if isinstance(x, np.generic):
        return x.item()
    return str(x)


def digest(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, default=json_default).encode()).hexdigest()


def atomic_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp.%d' % os.getpid())
    with open(tmp, 'w', encoding='utf-8') as f:
        json.dump(obj, f, ensure_ascii=False, indent=2, default=json_default, allow_nan=False)
        f.write('\n')
    os.replace(str(tmp), str(path))


def read_json(path):
    with open(path, encoding='utf-8') as f:
        return json.load(f)


def atomic_npz(path, **arrays):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp.%d' % os.getpid())
    with open(tmp, 'wb') as f:
        np.savez_compressed(f, **arrays)
    os.replace(str(tmp), str(path))


def load_config(path):
    with open(path, encoding='utf-8') as f:
        return yaml.safe_load(f)


def file_hash(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()
