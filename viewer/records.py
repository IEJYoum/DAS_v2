"""Immutable column revisions and a no-overwrite filesystem publisher.

The context is an explicit loaded cell universe, not the final bundle manifest.
The browser materializer implements the same rules with shared test vectors.
"""
from __future__ import annotations

import hashlib
import json
import os
import struct
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from .contracts import publication_time, validate_bases, validate_context, validate_record


def make_record(context, *, column, name, changes, scope, value_type="text",
                parent=None, operation=None, record_id=None, by="python"):
    record = {
        "contract": "dasv.record", "version": 1, "id": record_id or uuid4().hex,
        "operation": operation or uuid4().hex, "dataset": context["dataset"],
        "cell_index_rev": context["cell_index_rev"], "column": column, "name": name,
        "value_type": value_type, "parent": parent, "scope": list(scope),
        "changes": dict(changes), "by": by,
        "at": datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z"),
    }
    return validate_record(record, context)


def semantic_key(record, parent):
    """Ignore delivery metadata, but keep exact types and normalized parent identity."""
    def number(value):
        if type(value) in (int, float):
            return {"number": struct.pack(">d", 0.0 if value == 0 else float(value)).hex()}
        return value
    return json.dumps([
        record["dataset"], record["column"], record["name"],
        record["value_type"], parent, sorted(record["scope"]),
        [[key, number(value)] for key, value in sorted(record["changes"].items())],
    ], ensure_ascii=False, separators=(",", ":"))


def materialize(records, context, *, strict=False, bases=None):
    """Project valid lineages onto loaded cells; quarantine errors, never lose records.

    Dataset identity vouches for external cells; their membership cannot be checked
    by a subset bundle. Locally created edits use strict loaded-cell validation.
    """
    validate_context(context)
    bases = validate_bases([] if bases is None else bases)
    base_ids={base["revision"] for base in bases}
    pending, definitions, errors, rejected = {}, {}, [], set()
    for base in bases:
        definitions.setdefault(base["column"], set()).add((base["name"], base["value_type"]))
    def reject(record_id, column, reason):
        if record_id in base_ids:
            errors.append({"column":column,"records":[record_id],"reason":reason})
            return  # Invalid edit input cannot invalidate a trusted built source.
        if record_id is None or record_id not in rejected:
            if record_id is not None:
                rejected.add(record_id)
            errors.append({"column": column, "records": [record_id], "reason": reason})
    for record in records:
        try:
            validate_record(record, context, allow_external=True)
        except (ValueError, TypeError) as exc:
            identity = record if isinstance(record, dict) else {}
            reject(identity.get("id") if isinstance(identity.get("id"), str) else None,
                   identity.get("column"), str(exc))
            continue
        definitions.setdefault(record["column"], set()).add((record["name"], record["value_type"]))
        if record["parent"] is None and any(b["column"] == record["column"] for b in bases):
            reject(record["id"], record["column"], "built column edit needs a base parent")
        if record["id"] in pending and pending[record["id"]] != record:
            reject(record["id"], None, "record ID reused with different content")
        pending[record["id"]] = record
    for record in pending.values():
        if len(definitions[record["column"]]) > 1:
            reject(record["id"], record["column"], "column ID reused with different name/type")
    all_records = dict(pending)
    pending = {key: r for key, r in pending.items() if key not in rejected}
    aliases, nodes, signatures, operations = {}, {}, {}, {}
    for base in bases:
        revision = base["revision"]
        aliases[revision] = revision
        nodes[revision] = {"record":{**base, "id":revision, "at":"0001-01-01T00:00:00Z", "changes":{}},
                           "parent":None, "base":revision}
    while pending:
        progressed = False
        for record_id in sorted(list(pending), key=lambda key: (publication_time(pending[key]["at"]), key)):
            record = pending[record_id]
            raw_parent = record["parent"]
            if raw_parent in rejected:
                reject(record_id, record["column"], "quarantined ancestor")
                del pending[record_id]
                progressed = True
                continue
            if raw_parent is not None and raw_parent not in aliases:
                continue
            parent = aliases.get(raw_parent)
            if parent is not None:
                prior = nodes[parent]["record"]
                if any(record[k] != prior[k] for k in ("column", "name", "value_type")):
                    reject(record_id, record["column"], "parent column/name/type mismatch")
                    del pending[record_id]
                    progressed = True
                    continue
            signature = semantic_key(record, parent)
            operation = record["operation"]
            operations.setdefault(operation, []).append((record_id, signature))
            canonical = signatures.get(signature)
            if canonical is None:
                canonical = record_id
                nodes[canonical] = {"record": record, "parent": parent,
                                    "base":nodes[parent]["base"] if parent is not None else None}
                signatures[signature] = canonical
            aliases[record_id] = canonical
            del pending[record_id]
            progressed = True
        if not progressed:
            for record_id, record in pending.items():
                reason="missing built source revision: "+record["parent"] if isinstance(record["parent"],str) and record["parent"].startswith("built_") else "missing parent or cycle"
                reject(record_id, record["column"], reason)
            break
    for edits in operations.values():
        if len({signature for _, signature in edits}) > 1:
            for record_id, _ in edits:
                reject(record_id, all_records[record_id]["column"], "operation ID reused with different edit")
    # Include descendants and semantic aliases of a quarantined revision.
    changed = True
    while changed:
        changed = False
        for record_id, record in all_records.items():
            if record_id not in rejected and (record["parent"] in rejected or aliases.get(record_id) in rejected):
                reject(record_id, record["column"], "quarantined ancestor or alias")
                changed = True
    nodes = {key: node for key, node in nodes.items() if key not in rejected}
    aliases = {key: value for key, value in aliases.items() if key not in rejected}
    parents = {node["parent"] for node in nodes.values()}
    def lineage(node):
        path = [(publication_time(node["record"]["at"]), node["record"]["id"])]
        while node["parent"] is not None:
            node = nodes[node["parent"]]
            path.append((publication_time(node["record"]["at"]), node["record"]["id"]))
        return tuple(reversed(path))
    tips = sorted((node for key, node in nodes.items() if key not in parents),
                  key=lineage)
    reserved = {node["record"]["name"] for node in tips}
    used, columns = set(), []
    loaded = {obs for ids in context["scenes"].values() for obs in ids}
    for node in tips:
        record = node["record"]
        values, ancestor = {}, node
        while ancestor is not None:
            for key, value in ancestor["record"]["changes"].items():
                values.setdefault(key, value)
            ancestor = nodes[ancestor["parent"]] if ancestor["parent"] is not None else None
        name, suffix = record["name"], 2
        if name in used:
            while record["name"] + "_" + str(suffix) in used | reserved:
                suffix += 1
            name = record["name"] + "_" + str(suffix)
        used.add(name)
        columns.append({"column": record["column"], "revision": record["id"],
                        "name": name, "base_name": record["name"],
                        "value_type": record["value_type"],
                        "base":node["base"],
                        "values": {key: value for key, value in sorted(values.items()) if key in loaded},
                        "out_of_scope": sum(key not in loaded for key in values)})
    errors.sort(key=lambda error: (error["records"][0] or "", error["reason"]))
    if strict and errors:
        raise ValueError("; ".join(error["reason"] + ": " + str(error["records"][0]) for error in errors))
    return {"columns": columns, "aliases": dict(sorted(aliases.items())), "errors": errors}


def encode_record(record, context):
    validate_record(record, context, allow_external=True)
    payload = json.dumps(record, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
    return json.dumps({"contract": "dasv.file", "version": 1, "payload": payload,
                       "sha256": hashlib.sha256(payload.encode("utf-8")).hexdigest()},
                      ensure_ascii=False, separators=(",", ":"))


def decode_record(text, context):
    envelope = json.loads(text)
    if not isinstance(envelope, dict) or set(envelope) != {"contract", "version", "payload", "sha256"}:
        raise ValueError("invalid record envelope")
    if envelope["contract"] != "dasv.file" or type(envelope["version"]) is not int or envelope["version"] != 1:
        raise ValueError("unsupported record envelope")
    if not isinstance(envelope["payload"], str):
        raise ValueError("record payload must be text")
    if hashlib.sha256(envelope["payload"].encode("utf-8")).hexdigest() != envelope["sha256"]:
        raise ValueError("record integrity check failed")
    return validate_record(json.loads(envelope["payload"]), context, allow_external=True)


def write_record(store, record, context):
    """Reserve a record directory exclusively; publish a complete file inside it.

    Directory reservation avoids replacing an existing immutable record, even for
    concurrent retries with the same ID. An unfinished reservation stays visible
    as pending; recovery does not automatically steal another writer's directory.
    """
    encoded = encode_record(record, context)
    root = Path(store).resolve()
    root.mkdir(parents=True, exist_ok=True)
    target = root / record["id"]
    try:
        target.mkdir()
    except FileExistsError:
        final = target / "record.json"
        if not final.is_file():
            raise ValueError("record publication pending; retry later: " + record["id"])
        existing = decode_record(final.read_text(encoding="utf-8"), context)
        if existing != record:
            raise ValueError("immutable record ID collision: " + record["id"])
        return {"status": "already_written", "id": record["id"], "path": str(final)}
    temporary = target / "record.pending"
    with temporary.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(encoded)
        stream.flush()
        os.fsync(stream.fileno())
    final = target / "record.json"
    os.replace(temporary, final)
    return {"status": "written", "id": record["id"], "path": str(final)}


def load_store(store, context):
    validate_context(context)
    root = Path(store)
    records, pending, errors = [], [], []
    if root.exists():
        for directory in sorted(root.iterdir()):
            if not directory.is_dir():
                continue
            final = directory / "record.json"
            if not final.exists():
                pending.append(directory.name)
                continue
            try:
                record = decode_record(final.read_text(encoding="utf-8"), context)
                if record["id"] != directory.name:
                    raise ValueError("record ID does not match directory")
                records.append(record)
            except (ValueError, OSError) as exc:
                errors.append({"path": str(final), "error": str(exc)})
    return {"records": records, "pending": pending, "errors": errors}
