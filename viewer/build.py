"""Explicit scene-subset preparation with a shared disposable derivative cache.

This first producer writes a new core bundle, not a finished visualization app.
It never imports the old viewer or discovers a previous run's cells/annotations.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import re
import shutil
from itertools import zip_longest
from pathlib import Path

import numpy as np
from PIL import Image

from support.filesystem_utils import atomic_write_json, atomic_write_with_retry
from support.image_sources import read_channel
from support.path_compat import resolve_native_path
from .contracts import text, validate_context
from .geometry import decode_mask, encode_mask


def display_pixels(image, *, percentile=99.7):
    """Display proxy only: zero-based percentile scaling, no measurement changes."""
    values = np.asarray(image, dtype=np.float32)
    if values.ndim != 2 or not values.size or not np.isfinite(values).all():
        raise ValueError("channel needs finite, nonempty 2D pixels")
    if not 0 < percentile <= 100:
        raise ValueError("percentile must be in (0,100]")
    scale = float(np.percentile(values, percentile))
    if scale<=0:
        scale=float(values.max())  # A rare positive signal must not disappear when the percentile is zero.
    if scale <= 0:
        return np.zeros(values.shape, dtype=np.uint8)
    return (np.clip(values / scale, 0, 1) * 255).astype(np.uint8)


def source_state(path):
    path = resolve_native_path(path, must_exist=True, kind="file")
    stat = path.stat()
    return {"path": str(path), "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
            "ctime_ns": stat.st_ctime_ns, "device": stat.st_dev, "inode": stat.st_ino}


def file_digest(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def source_signature(path, cache_root, *, verify=False):
    """Portable content identity; native stats only guard a disposable hash memo."""
    if type(verify) is not bool:
        raise ValueError("verify_source must be boolean")
    state = source_state(path)
    key = hashlib.sha256(state["path"].encode("utf-8")).hexdigest()
    memo = Path(cache_root) / "source_hashes" / (key + ".json")
    digest = None
    if not verify and memo.is_file():
        try:
            saved = json.loads(memo.read_text(encoding="utf-8"))
            if (set(saved) == {"version", "state", "sha256"} and type(saved["version"]) is int and saved["version"] == 1
                    and saved["state"] == state and isinstance(saved["sha256"], str)
                    and re.fullmatch(r"[0-9a-f]{64}", saved["sha256"])):
                digest = saved["sha256"]
        except (ValueError, TypeError, OSError):
            pass  # The hash memo is disposable, not annotation data.
    status = "memoized"
    if digest is None:
        digest = file_digest(state["path"])
        if source_state(state["path"]) != state:
            raise ValueError("source changed while hashing: " + state["path"])
        atomic_write_json(memo, {"version":1, "state":state, "sha256":digest})
        status = "verified" if verify else "computed"
    return {"identity":{"size":state["size"], "sha256":digest}, "state":state, "status":status}


def prepare_asset(source, kind, cache_root, *, verify_source=False):
    if kind not in ("channel", "geometry"):
        raise ValueError("unknown prepared asset kind")
    signature = source_signature(source, cache_root, verify=verify_source)
    dependencies = {"kind": kind, "source": signature["identity"], "version": 2,
                    "settings": {"percentile": 99.7,"zero_scale":"positive_max"} if kind == "channel" else {"codec": "pixel-runs-zlib-u32le"}}
    key = hashlib.sha256(json.dumps(dependencies, sort_keys=True).encode()).hexdigest()
    directory = Path(cache_root) / key
    artifact = directory / ("image.png" if kind == "channel" else "geometry.json")
    metadata = directory / "metadata.json"
    cached = None
    if artifact.is_file() and metadata.is_file():
        try:
            candidate = json.loads(metadata.read_text(encoding="utf-8"))
            if candidate["dependencies"] == dependencies and file_digest(artifact) == candidate["sha256"]:
                if kind == "channel":
                    with Image.open(artifact) as image:
                        if image.mode != "L" or list(image.size) != candidate["size"]:
                            raise ValueError("invalid cached channel grid/mode")
                        image.verify()
                else:
                    geometry = json.loads(artifact.read_text(encoding="utf-8"))
                    decode_mask(geometry)
                    if [geometry["width"], geometry["height"]] != candidate["size"]:
                        raise ValueError("invalid cached geometry grid")
                cached = candidate
        except (ValueError, KeyError, TypeError, OSError):
            cached = None
    if cached is None:
        image = read_channel(signature["state"]["path"])
        if source_state(source) != signature["state"]:
            raise ValueError("source changed while reading pixels: " + str(source))
        if kind == "channel":
            pixels = display_pixels(image)
            atomic_write_with_retry(artifact, lambda temporary: Image.fromarray(pixels).save(temporary, format="PNG"),
                                    retry_seconds=1, max_minutes=1, require_nonempty=True)
            size = [pixels.shape[1], pixels.shape[0]]
        else:
            geometry = encode_mask(image)
            if not np.array_equal(decode_mask(geometry), image):
                raise ValueError("geometry reconstruction changed source mask pixels")
            atomic_write_json(artifact, geometry)
            size = [geometry["width"], geometry["height"]]
        cached = {"dependencies": dependencies, "size": size, "sha256": file_digest(artifact)}
        atomic_write_json(metadata, cached)
        status = "written"
    else:
        status = "reused"
    if source_state(source) != signature["state"]:
        raise ValueError("source changed during asset preparation: " + str(source))
    return {"key": key, "kind": kind, "path": str(artifact), "size": cached["size"],
            "source":signature["state"], "source_hash":signature["status"],
            "dependencies": dependencies, "sha256": cached["sha256"], "status": status}


def build_bundle(context, sources, selection, cache_root, out, *, verify_sources=False):
    """sources[scene] = {mask, channels:{name:path}, labels:{original_obs:integer}}."""
    validate_context(context)
    if type(verify_sources) is not bool:
        raise ValueError("verify_sources must be boolean")
    if (not isinstance(selection, dict) or not {"scenes", "channels"} <= set(selection) <= {"scenes", "channels", "cells"}):
        raise ValueError("selection needs explicit scenes/channels, with optional exact cells")
    for key in ("scenes", "channels"):
        values = selection[key]
        if (not isinstance(values, list) or not values or any(not isinstance(v, str) for v in values)
                or len(values) != len(set(values))):
            raise ValueError("selection " + key + " must be nonempty/distinct; empty is not all")
    cells = selection.get("cells", {})
    if not isinstance(cells, dict) or set(cells) - set(selection["scenes"]):
        raise ValueError("cell selection names an unselected scene")
    selected = {}
    for scene in selection["scenes"]:
        if scene not in context["scenes"] or scene not in sources:
            raise ValueError("unknown scene: " + scene)
        requested = cells.get(scene, context["scenes"][scene])
        if (not isinstance(requested, list) or not requested or any(not isinstance(v, str) for v in requested)
                or len(set(requested)) != len(requested) or set(requested) - set(context["scenes"][scene])):
            raise ValueError("invalid/empty exact cell selection in " + scene)
        source = sources[scene]
        if set(source) != {"mask", "channels", "labels"}:
            raise ValueError("source needs exact mask/channels/labels in " + scene)
        labels = [source["labels"].get(obs) for obs in requested]
        if any(type(n) is not int or not 0 < n <= 2**32 - 1 for n in labels) or len(labels) != len(set(labels)):
            raise ValueError("selected cells need unique positive explicit mask labels in " + scene)
        source_state(source["mask"])
        for channel in selection["channels"]:
            if channel not in source["channels"]:
                raise ValueError("missing channel " + channel + " in " + scene)
            source_state(source["channels"][channel])
        requested_set = set(requested)
        selected[scene] = [obs for obs in context["scenes"][scene] if obs in requested_set]
    out = Path(out)
    if out.exists():
        raise ValueError("output already exists; choose a new bundle path")
    built, assets = {}, []
    for scene, obs_ids in selected.items():
        source = sources[scene]
        geometry_asset = prepare_asset(source["mask"], "geometry", cache_root, verify_source=verify_sources)
        geometry = json.loads(Path(geometry_asset["path"]).read_text(encoding="utf-8"))
        mask_labels = set(geometry["labels"])
        missing = [obs for obs in obs_ids if source["labels"][obs] not in mask_labels]
        if missing:
            raise ValueError("selected obs IDs have no source mask label in " + scene + ": " + str(missing[:10]))
        assets.append(geometry_asset)
        channels = {}
        for name in selection["channels"]:
            asset = prepare_asset(source["channels"][name], "channel", cache_root, verify_source=verify_sources)
            if asset["size"] != geometry_asset["size"]:
                raise ValueError("channel/mask dimensions differ in " + scene)
            channels[name] = asset
            assets.append(asset)
        built[scene] = {"size": geometry_asset["size"], "geometry": geometry_asset,
                        "channels": channels, "labels": [source["labels"][obs] for obs in obs_ids]}
    out.mkdir(parents=True)
    (out / "assets").mkdir()
    unique = {asset["key"]: asset for asset in assets}
    for asset in unique.values():
        destination = out / "assets" / (asset["key"] + Path(asset["path"]).suffix)
        shutil.copyfile(asset["path"], destination)
    scenes = {}
    for scene, item in built.items():
        relative = lambda asset: "assets/" + asset["key"] + Path(asset["path"]).suffix
        scenes[scene] = {"size": item["size"], "geometry": relative(item["geometry"]),
                         "channels": {name: relative(asset) for name, asset in item["channels"].items()},
                         "labels": item["labels"]}
    selected_context = {**context, "scenes": selected}
    identity = {"base": context["cell_index_rev"], "scenes": selected,
                "mapping": {scene: item["labels"] for scene, item in built.items()},
                "geometry": {scene: item["geometry"]["key"] for scene, item in built.items()}}
    selected_context["cell_index_rev"] = hashlib.sha256(json.dumps(identity, ensure_ascii=False, sort_keys=True).encode()).hexdigest()
    index = {"contract": "dasv.bundle", "version": 1, "context": selected_context,
             "scenes": scenes, "capabilities": {"prepared_assets": True, "renderer": False}}
    report = {"status": "prepared", "selection": selection, "cells": sum(map(len, selected.values())),
              "assets": list(unique.values()), "written": sum(a["status"] == "written" for a in unique.values()),
              "reused": sum(a["status"] == "reused" for a in unique.values()),
              "signature_strength": "full source SHA-256 + size + settings/codec; stat-memoized digests unless verify_sources=True; artifact SHA-256",
              "note": "Prepared core data only; not a finished viewer application. Full-resolution PNGs; LOD deferred."}
    atomic_write_json(out / "index.json", index)
    atomic_write_json(out / "build_report.json", report)
    return {"index": index, "report": report, "out": str(out.resolve())}


def preflight_tree_triplet(run, scenes):
    """Stream the supplied run's triplet, keeping only selected mapping/XY facts.

    No image decoding, classifier import, directory tree scan, or data writes.
    Source image resolution remains a later explicit adapter operation.
    """
    run = Path(run)
    if not isinstance(scenes, list) or not scenes or len(set(scenes)) != len(scenes):
        raise ValueError("preflight needs distinct explicit scenes")
    export = json.loads((run / "das_triplet/export.json").read_text(encoding="utf-8"))
    for scene in scenes:
        if scene not in export["source_masks"]:
            raise ValueError("scene absent from exported source masks: " + scene)
    paths = [run / "das_triplet" / (export["stem"] + suffix) for suffix in ("_obs.csv", "_df.csv", "_dfxy.csv")]
    counts = dict.fromkeys(scenes, 0)
    first, seen, labels = {}, set(), {scene: set() for scene in scenes}
    total = 0
    with paths[0].open(newline="", encoding="utf-8-sig") as a, paths[1].open(newline="", encoding="utf-8-sig") as b, paths[2].open(newline="", encoding="utf-8-sig") as c:
        obs, df, xy = csv.DictReader(a), csv.reader(b), csv.DictReader(c)
        next(df)
        obs_key, xy_key = obs.fieldnames[0], xy.fieldnames[0]
        if not {"slide_scene", "cellid"} <= set(obs.fieldnames) or not {"DAPI_X", "DAPI_Y"} <= set(xy.fieldnames):
            raise ValueError("triplet lacks explicit slide_scene/cellid/DAPI_X/DAPI_Y")
        for rows in zip_longest(obs, df, xy):
            if any(row is None for row in rows):
                raise ValueError("triplet row counts differ")
            row, features, coords = rows
            key = row[obs_key]
            if features[0] != key or coords[xy_key] != key:
                raise ValueError("triplet indexes differ at row " + str(total))
            total += 1
            scene = row["slide_scene"]
            if scene not in counts:
                continue
            label = int(row["cellid"])
            if not key or key in seen or label <= 0 or label in labels[scene]:
                raise ValueError("duplicate/invalid selected cell identity: " + key)
            values = [float(coords[column]) if coords[column] else None for column in ("DAPI_X", "DAPI_Y")]
            if any(v is None or not math.isfinite(v) for v in values):
                raise ValueError("selected coordinate pair is missing/nonfinite: " + key)
            seen.add(key); labels[scene].add(label); counts[scene] += 1
            first.setdefault(scene, {"obs": key, "label": label, "xy": values})
    if any(not count for count in counts.values()):
        raise ValueError("requested scene has no current obs cells")
    masks = {}
    for scene in scenes:
        native = resolve_native_path(export["source_masks"][scene])
        masks[scene] = {"entered": export["source_masks"][scene], "resolved": str(native), "exists": native.is_file()}
    return {"triplet_rows": total, "selected_rows": sum(counts.values()), "scenes": counts, "first_cells": first,
            "source_masks": masks, "mask_labels_validated": False, "image_sources_resolved": False,
            "coordinates": export.get("coordinates"), "measurements": export.get("df"),
            "note": "Table/metadata preflight only. No source mask pixels read and no viewer generated."}
