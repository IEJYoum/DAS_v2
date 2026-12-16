"""Read-only scene columns, separate from sparse edit records and image assets."""
from __future__ import annotations

import base64
import argparse
import csv
import hashlib
import json
import math
import re
import shutil
import time
import zlib
from contextlib import ExitStack
from itertools import zip_longest
from pathlib import Path

import numpy as np

from support.filesystem_utils import atomic_write_json, atomic_write_with_retry
from .build import source_state
from .contracts import MAX_NUMBER, text, validate_bases, validate_context


def canonical(value):
    return json.dumps(value, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def write_lf(path, text):
    """UTF-8 text with LF line endings; Path.write_text(newline=) needs Python 3.10."""
    with open(path, "w", encoding="utf-8", newline="\n") as stream:
        stream.write(text)


def row_revision(ids):
    return hashlib.sha256(canonical(ids).encode("utf-8")).hexdigest()


def bases(columns):
    if not isinstance(columns,list) or any(not isinstance(c,dict) or not {"column","name","value_type","revision"} <= set(c) for c in columns):
        raise ValueError("invalid built column metadata")
    return validate_bases([{key:c[key] for key in ("column", "name", "value_type", "revision")} for c in columns])


def validate_columns(columns, context):
    validate_context(context)
    bases(columns)
    seen = set()
    for column in columns:
        if set(column) != {"column", "name", "value_type", "revision", "scenes"} or column["column"] in seen:
            raise ValueError("invalid/duplicate built column")
        seen.add(column["column"])
        if not isinstance(column["scenes"], dict) or set(column["scenes"]) != set(context["scenes"]):
            raise ValueError("built column scenes differ from context")
        for scene, ref in column["scenes"].items():
            if (not isinstance(ref, dict) or set(ref) != {"path", "sha256", "row_rev", "count"}
                    or not isinstance(ref["sha256"], str) or not re.fullmatch(r"[0-9a-f]{64}", ref["sha256"])
                    or ref["path"] != "columns/" + ref["sha256"] + ".js"
                    or type(ref["count"]) is not int or ref["count"] != len(context["scenes"][scene])
                    or ref["row_rev"] != row_revision(context["scenes"][scene])):
                raise ValueError("invalid chunk reference/row alignment: " + scene)
    return columns


def encode_chunk(values, kind, *, scene, row_rev):
    if not isinstance(values, list) or not 0<len(values)<=10000000 or kind not in ("text", "number", "boolean"):
        raise ValueError("chunk requires nonempty typed values")
    categories = []
    if kind == "number":
        for value in values:
            if value is not None and (type(value) not in (int, float) or abs(value) > MAX_NUMBER or not math.isfinite(value)):
                raise ValueError("invalid numeric chunk value")
        array = np.asarray([np.nan if v is None else v for v in values], dtype="<f8")
    else:
        for value in values:
            if value is not None and ((kind == "text" and not isinstance(value, str)) or (kind == "boolean" and type(value) is not bool)):
                raise ValueError("invalid categorical chunk value")
        categories = sorted({v for v in values if v is not None})
        codes = {value:i + 1 for i, value in enumerate(categories)}
        array = np.asarray([0 if v is None else codes[v] for v in values], dtype="<u4")
    return {"contract":"dasv.column", "version":1, "scene":scene, "row_rev":row_rev,
            "count":len(values), "value_type":kind, "codec":"f64le-zlib" if kind == "number" else "u32le-zlib",
            "categories":categories, "data":base64.b64encode(zlib.compress(array.tobytes())).decode("ascii")}


def decode_chunk(chunk):
    if not isinstance(chunk, dict) or set(chunk) != {"contract", "version", "scene", "row_rev", "count", "value_type", "codec", "categories", "data"}:
        raise ValueError("invalid column chunk fields")
    kind, count = chunk["value_type"], chunk["count"]
    if (chunk["contract"] != "dasv.column" or type(chunk["version"]) is not int or chunk["version"] != 1
            or type(count) is not int or not 0 < count <= 10000000 or kind not in ("text", "number", "boolean")
            or chunk["codec"] != ("f64le-zlib" if kind == "number" else "u32le-zlib")):
        raise ValueError("unsupported/oversized column chunk")
    text(chunk["scene"],"scene")
    if not isinstance(chunk["row_rev"],str) or not re.fullmatch(r"[0-9a-f]{64}",chunk["row_rev"]):
        raise ValueError("invalid row revision")
    size = count * (8 if kind == "number" else 4)
    if not isinstance(chunk["data"],str):
        raise ValueError("column data must be base64 text")
    decoder = zlib.decompressobj()
    raw = decoder.decompress(base64.b64decode(chunk["data"], validate=True), size + 1)
    if len(raw) != size or not decoder.eof or decoder.unused_data or decoder.unconsumed_tail:
        raise ValueError("column byte length differs from declaration")
    array = np.frombuffer(raw, dtype="<f8" if kind == "number" else "<u4")
    categories = chunk["categories"]
    if not isinstance(categories, list):
        raise ValueError("invalid column categories")
    if kind == "number":
        if categories or np.isinf(array).any() or (np.abs(array[~np.isnan(array)]) > MAX_NUMBER).any():
            raise ValueError("invalid numeric chunk")
        return [None if np.isnan(v) else float(v) for v in array]
    if (any((kind == "text" and not isinstance(v, str)) or (kind == "boolean" and type(v) is not bool) for v in categories)
            or len(set(categories)) != len(categories) or categories != sorted(categories) or (array > len(categories)).any()):
        raise ValueError("invalid category codes")
    if kind == "text":
        for value in categories:
            value.encode("utf-8")
    return [None if code == 0 else categories[int(code) - 1] for code in array]


def chunk_script(chunk):
    payload = canonical(chunk)
    digest = hashlib.sha256(payload.encode("utf-8")).hexdigest()
    script = "DASV.columns.receive(" + json.dumps(digest) + "," + json.dumps(payload, ensure_ascii=False).replace("</", "<\\/") + ");\n"
    return digest, script


def read_chunk(path, expected):
    script = Path(path).read_text(encoding="utf-8")
    prefix = "DASV.columns.receive(" + json.dumps(expected) + ","
    if not script.startswith(prefix) or not script.endswith(");\n"):
        raise ValueError("invalid chunk script envelope")
    payload = json.loads(script[len(prefix):-3])
    if hashlib.sha256(payload.encode("utf-8")).hexdigest() != expected:
        raise ValueError("column integrity check failed")
    chunk = json.loads(payload)
    decode_chunk(chunk)
    return chunk


def csv_value(raw, kind):
    if raw == "":
        return None
    if kind == "text":
        raw.encode("utf-8")
        return raw
    if kind == "boolean":
        if raw.lower() not in ("true", "false"):
            raise ValueError("boolean CSV column requires true/false")
        return raw.lower() == "true"
    value = float(raw)
    if math.isnan(value):
        return None
    if not math.isfinite(value) or abs(value) > MAX_NUMBER:
        raise ValueError("nonfinite/out-of-range numeric CSV value")
    return 0.0 if value == 0 else value


def build_table_bundle(paths, scenes, columns, *, dataset, cache_root, out):
    """Stream aligned triplet CSVs; hash full requested columns, emit selected scenes."""
    started=time.monotonic()
    text(dataset, "dataset")
    if not isinstance(paths, dict) or set(paths) != {"obs", "df", "dfxy"}:
        raise ValueError("table builder requires explicit obs/df/dfxy paths")
    if not isinstance(scenes, list) or not scenes or any(not isinstance(s, str) for s in scenes) or len(set(scenes)) != len(scenes):
        raise ValueError("table builder requires distinct selected scenes")
    if not isinstance(columns, list) or not columns:
        raise ValueError("table builder requires explicit columns")
    for column in columns:
        if (not isinstance(column, dict) or set(column) != {"table", "name", "value_type"} or not isinstance(column["table"],str) or column["table"] not in paths
                or column["value_type"] not in ("text", "number", "boolean")):
            raise ValueError("invalid requested table column")
        text(column["name"], "column name")
    if len({c["name"] for c in columns}) != len(columns):
        raise ValueError("requested column names must be distinct")
    out, cache = Path(out), Path(cache_root)
    if out.exists():
        raise ValueError("output already exists; choose a new bundle path")
    states = {key:source_state(path) for key, path in paths.items()}
    selected = {scene:[] for scene in scenes}
    values = [{scene:[] for scene in scenes} for _ in columns]
    hashes = [hashlib.sha256(canonical([dataset,c]).encode("utf-8")) for c in columns]
    seen, total = set(), 0
    with ExitStack() as stack:
        readers = {key:csv.reader(stack.enter_context(Path(state["path"]).open(encoding="utf-8-sig", newline=""))) for key,state in states.items()}
        headers = {key:next(reader,None) for key, reader in readers.items()}
        if any(not header for header in headers.values()):
            raise ValueError("triplet table is empty")
        if any(len(header) != len(set(header)) for header in headers.values()) or "slide_scene" not in headers["obs"]:
            raise ValueError("duplicate headers or missing slide_scene")
        for c in columns:
            if c["name"] not in headers[c["table"]]:
                raise ValueError("missing requested column: "+c["table"]+"."+c["name"])
        positions = [headers[c["table"]].index(c["name"]) for c in columns]
        scene_pos = headers["obs"].index("slide_scene")
        for parts in zip_longest(*(readers[key] for key in ("obs", "df", "dfxy"))):
            if any(row is None for row in parts):
                raise ValueError("triplet row counts differ")
            rows = dict(zip(("obs", "df", "dfxy"), parts))
            if any(len(row) != len(headers[key]) for key,row in rows.items()) or len({row[0] for row in parts}) != 1:
                raise ValueError("triplet index/row width mismatch at row " + str(total))
            obs, scene = rows["obs"][0], rows["obs"][scene_pos]
            text(obs, "obs ID"); text(scene, "slide_scene")
            if obs in seen:
                raise ValueError("duplicate obs ID: " + obs)
            seen.add(obs); total += 1
            if scene in selected:
                selected[scene].append(obs)
            for i,c in enumerate(columns):
                value = csv_value(rows[c["table"]][positions[i]], c["value_type"])
                hashes[i].update((canonical([scene,obs,value]) + "\n").encode("utf-8"))
                if scene in selected:
                    values[i][scene].append(value)
    if any(not ids for ids in selected.values()):
        raise ValueError("selected scene has no current cells")
    if any(source_state(paths[key]) != state for key,state in states.items()):
        raise ValueError("triplet source changed during table preparation")
    context = {"contract":"dasv.context", "version":1, "dataset":dataset,
               "cell_index_rev":hashlib.sha256(canonical(selected).encode("utf-8")).hexdigest(), "scenes":selected}
    descriptors, artifacts = [], []
    for request, column_values, digest in zip(columns, values, hashes):
        descriptor = {"column":"col_" + hashlib.sha256(canonical([dataset,request["table"],request["name"]]).encode("utf-8")).hexdigest()[:32],
                      "name":request["name"], "value_type":request["value_type"], "revision":"built_" + digest.hexdigest(), "scenes":{}}
        for scene, ids in selected.items():
            chunk = encode_chunk(column_values[scene], request["value_type"], scene=scene, row_rev=row_revision(ids))
            key, script = chunk_script(chunk)
            artifact = cache / "columns" / (key + ".js")
            reused = artifact.is_file() and artifact.read_text(encoding="utf-8") == script
            if not reused:
                atomic_write_with_retry(artifact, lambda p:write_lf(p, script), retry_seconds=1, max_minutes=1, require_nonempty=True)
            artifacts.append({"path":str(artifact), "key":key, "status":"reused" if reused else "written", "bytes":artifact.stat().st_size})
            descriptor["scenes"][scene] = {"path":"columns/" + key + ".js", "sha256":key, "row_rev":chunk["row_rev"], "count":len(ids)}
        descriptors.append(descriptor)
    validate_columns(descriptors, context)
    out.mkdir(parents=True); (out / "columns").mkdir()
    for asset in artifacts:
        shutil.copyfile(asset["path"], out / "columns" / (asset["key"] + ".js"))
    index = {"contract":"dasv.bundle", "version":1, "context":context,
             "scenes":{scene:{} for scene in selected}, "columns":descriptors,
             "capabilities":{"prepared_tables":True, "prepared_assets":False, "renderer":False}}
    report = {"source_rows":total, "selected_rows":sum(map(len,selected.values())), "assets":artifacts,
              "written":sum(a["status"] == "written" for a in artifacts), "reused":sum(a["status"] == "reused" for a in artifacts),
              "source":states, "source_columns":columns, "seconds":round(time.monotonic()-started,3),
              "note":"Tables only. No TIFF discovery/read, image or geometry preparation."}
    atomic_write_json(out / "index.json", index); atomic_write_json(out / "build_report.json", report)
    return {"index":index, "report":report, "out":str(out.resolve())}


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    for key in ("obs","df","dfxy","dataset","cache","out"):
        parser.add_argument("--"+key,required=True)
    parser.add_argument("--scene",action="append",required=True)
    parser.add_argument("--column",action="append",required=True,help="TABLE:TYPE:NAME (obs:text:predicted_class)")
    args=parser.parse_args(argv)
    try:
        columns=[]
        for value in args.column:
            parts=value.split(":",2)
            if len(parts)!=3:
                raise ValueError("column must be TABLE:TYPE:NAME")
            columns.append(dict(zip(("table","value_type","name"),parts)))
        result=build_table_bundle({key:getattr(args,key) for key in ("obs","df","dfxy")},args.scene,columns,
                                  dataset=args.dataset,cache_root=args.cache,out=args.out)
        print(json.dumps({"ok":True,"out":result["out"],"rows":result["report"]["selected_rows"],"written":result["report"]["written"],"reused":result["report"]["reused"],"seconds":result["report"]["seconds"]}))
        return 0
    except (ValueError,OSError,StopIteration) as exc:
        print(json.dumps({"ok":False,"error":str(exc)}))
        return 1


if __name__=="__main__":
    raise SystemExit(main())
