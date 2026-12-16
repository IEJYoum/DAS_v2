"""Shared on-disk store of resampled masks and resampled+normalized marker planes.

Every model trained on a source needs the same planes; computing them once per
(raw file, preprocessing) and sharing them across runs and processes removes repeated
staging and normalization. Entries are keyed by the raw file's resolved path, size and
mtime plus every preprocessing setting and STORE_VERSION; a changed raw file or setting
makes a new entry, never a stale hit. Writes are atomic (temp file + rename), so
parallel runs computing the same entry are safe (identical content, last rename wins).
Nothing is deleted automatically; the store lives on local disk (training.cache_dir).
"""
import hashlib
import json
import os
from pathlib import Path

import numpy as np

# Bump when resampling or normalization code changes meaning.
STORE_VERSION = 'v1: PIL bilinear intensity / nearest mask resample, then data.normalize_marker'


class PlaneStore:
    def __init__(self, root):
        self.root = Path(root) / 'plane_store_v1'
        self.root.mkdir(parents=True, exist_ok=True)
        self.hits = self.misses = 0

    def _key(self, kind, raw, **settings):
        raw = Path(raw).resolve()
        info = raw.stat()
        key = {'kind': kind, 'raw': str(raw), 'size': info.st_size, 'mtime_ns': info.st_mtime_ns,
               'version': STORE_VERSION, **settings}
        digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:24]
        return key, self.root / kind / digest

    def _get(self, kind, raw, compute, **settings):
        key, folder = self._key(kind, raw, **settings)
        if (folder / 'meta.json').is_file():
            self.hits += 1
            return folder / 'plane.npy', json.loads((folder / 'meta.json').read_text(encoding='utf-8'))
        self.misses += 1
        plane, extra = compute()
        folder.mkdir(parents=True, exist_ok=True)
        tmp = folder / f'plane.{os.getpid()}.tmp.npy'
        np.save(tmp, plane)
        os.replace(tmp, folder / 'plane.npy')
        meta = {'key': key, 'shape': list(plane.shape), 'dtype': str(plane.dtype), **extra}
        tmp = folder / f'meta.{os.getpid()}.tmp'
        tmp.write_text(json.dumps(meta, indent=2), encoding='utf-8')
        os.replace(tmp, folder / 'meta.json')  # meta last: its presence marks a complete entry
        return folder / 'plane.npy', meta

    def mask(self, raw, source_um, target_um, compute):
        return self._get('mask', raw, compute, source_um=source_um, target_um=target_um)

    def marker(self, raw, source_um, target_um, background, upper_percentile, compute, lower_percentile=0.0):
        # lower_percentile joins the key only when set, so entries made before it existed stay valid.
        floor = {'lower_percentile': lower_percentile} if lower_percentile else {}
        return self._get('marker', raw, compute, source_um=source_um, target_um=target_um,
                         background=background, upper_percentile=upper_percentile, **floor)
