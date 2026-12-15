"""Lossless per-label horizontal pixel runs (the plan's explicit RLE fallback).

No contour simplification, coordinate rounding, or scene/cell-name inference.
The same small decoder exists in engine/geometry.js for exact golden tests.
"""
from __future__ import annotations

import base64
import zlib

import numpy as np


def encode_mask(mask):
    mask = np.asarray(mask)
    if mask.ndim != 2 or not all(mask.shape) or mask.dtype.kind not in "ui":
        raise ValueError("mask must be a nonempty 2D unsigned/nonnegative integer array")
    if np.any(mask < 0) or int(mask.max()) > np.iinfo(np.uint32).max:
        raise ValueError("labels must fit uint32; zero is background")
    height, width = mask.shape
    if height > 2**32 - 1 or width > 2**32 - 1:
        raise ValueError("mask dimensions must fit uint32")
    cells = {}
    for y, row in enumerate(mask):
        edges = np.flatnonzero(np.r_[True, row[1:] != row[:-1], True])
        for x0, x1 in zip(edges[:-1], edges[1:]):
            label = int(row[x0])
            if label:
                cells.setdefault(label, []).append((y, int(x0), int(x1)))
    labels = sorted(cells)
    offsets, runs, bounds = [0], [], []
    for label in labels:
        current = cells[label]
        runs.extend(current)
        offsets.append(len(runs))
        bounds.append([min(r[1] for r in current), current[0][0],
                       max(r[2] for r in current), current[-1][0] + 1])
    if len(runs) > 2**32 - 1:
        raise ValueError("run offsets exceed uint32")
    packed = np.asarray(runs, dtype="<u4").reshape(-1, 3).tobytes()
    return {"contract": "dasv.geometry", "version": 1, "codec": "pixel-runs-zlib-u32le",
            "width": width, "height": height, "labels": labels, "offsets": offsets,
            "bounds": bounds, "run_count": len(runs),
            "data": base64.b64encode(zlib.compress(packed)).decode("ascii")}


def unpack_runs(geometry, *, max_pixels=100_000_000, max_runs=100_000_000):
    fields = {"contract", "version", "codec", "width", "height", "labels", "offsets", "bounds", "run_count", "data"}
    if not isinstance(geometry, dict) or set(geometry) != fields:
        raise ValueError("geometry fields do not match")
    if type(geometry["version"]) is not int or (geometry["contract"], geometry["version"], geometry["codec"]) != ("dasv.geometry", 1, "pixel-runs-zlib-u32le"):
        raise ValueError("unsupported geometry contract/version/codec")
    width, height, count = (geometry[k] for k in ("width", "height", "run_count"))
    if any(type(n) is not int for n in (width, height, count)) or width <= 0 or height <= 0 or count < 0:
        raise ValueError("invalid geometry dimensions/count")
    if width * height > max_pixels or count > max_runs or count > width * height:
        raise ValueError("geometry exceeds requested decode limits")
    labels, offsets = geometry["labels"], geometry["offsets"]
    if (not isinstance(labels, list) or any(type(v) is not int or not 0 < v <= 2**32 - 1 for v in labels)
            or labels != sorted(set(labels)) or not isinstance(offsets, list)
            or len(offsets) != len(labels) + 1 or offsets[0] != 0 or offsets[-1] != count
            or any(type(v) is not int for v in offsets)
            or any(a >= b for a, b in zip(offsets, offsets[1:]))):
        raise ValueError("invalid labels/run offsets")
    decoder = zlib.decompressobj()
    raw = decoder.decompress(base64.b64decode(geometry["data"], validate=True), count * 12 + 1)
    if len(raw) != count * 12 or not decoder.eof or decoder.unused_data:
        raise ValueError("compressed run length does not match declaration")
    runs = np.frombuffer(raw, dtype="<u4").reshape(-1, 3)
    bounds = []
    for start, stop in zip(offsets, offsets[1:]):
        current = runs[start:stop]
        if any(y >= height or x0 >= x1 or x1 > width for y, x0, x1 in current):
            raise ValueError("run outside geometry bounds")
        if any(tuple(a) >= tuple(b) for a, b in zip(current, current[1:])):
            raise ValueError("runs must be ordered within a cell")
        bounds.append([int(current[:, 1].min()), int(current[:, 0].min()),
                       int(current[:, 2].max()), int(current[:, 0].max()) + 1])
    if geometry["bounds"] != bounds:
        raise ValueError("cell bounds do not match runs")
    if any(not isinstance(box, list) or len(box) != 4 or any(type(v) is not int for v in box)
           for box in geometry["bounds"]):
        raise ValueError("cell bounds must be integer arrays")
    if len(runs)>1:
        ordered=runs[np.lexsort((runs[:,1],runs[:,0]))]
        if np.any((ordered[1:,0]==ordered[:-1,0]) & (ordered[1:,1]<ordered[:-1,2])):
            raise ValueError("overlapping pixel runs")
    return runs


def cell_runs(geometry, runs, label):
    """Use one validated unpack_runs result for many cells; no scene raster."""
    if type(label) is not int:
        raise ValueError("mask label must be an integer")
    position=int(np.searchsorted(geometry["labels"],label))
    if position>=len(geometry["labels"]) or geometry["labels"][position]!=label:
        raise ValueError("unknown mask label: "+str(label))
    return runs[geometry["offsets"][position]:geometry["offsets"][position+1]]


def decode_mask(geometry, **limits):
    runs = unpack_runs(geometry, **limits)
    mask = np.zeros((geometry["height"], geometry["width"]), dtype=np.uint32)
    for label, start, stop in zip(geometry["labels"], geometry["offsets"], geometry["offsets"][1:]):
        for y, x0, x1 in runs[start:stop]:
            mask[y, x0:x1] = label
    return mask
