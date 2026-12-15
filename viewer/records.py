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

from .contracts import validate_context, validate_record


def make_record(context, *, column, name, changes, scope, value_type="text",
                parent=None, operation=None, record_id=None, by="python"):
    record = {
        "contract": "dasv.record", "version": 1, "id": record_id or uuid4().hex,
        "operation": operation or uuid4().hex, "dataset": context["dataset"],
        "cell_index_rev": context["cell_index_rev"], "column": column, "name": name,
        "value_type": value_type, "parent": parent, "scope": list(scope),
        "changes": dict(changes), "by": by, "at": datetime.now(timezone.utc).isoformat(),
    }
    return validate_record(record, context)


def semantic_key(record, parent):
    """Ignore delivery metadata, but keep exact types and normalized parent identity."""
    def number(value):
        if type(value) in (int, float):
            return {"number": struct.pack(">d", 0.0 if value == 0 else float(value)).hex()}
        return value
    return json.dumps([
        record["dataset"], record["cell_index_rev"], record["column"], record["name"],
        record["value_type"], parent, sorted(record["scope"]),
        [[key, number(value)] for key, value in sorted(record["changes"].items())],
    ], ensure_ascii=False, separators=(",", ":"))


def materialize(records, context):
    """Return all leaf versions, preserving sibling forks and exact row identities."""
    validate_context(context)
    pending, definitions = {}, {}
    for record in records:
        validate_record(record, context)
        definition = (record["name"], record["value_type"])
        if record["column"] in definitions and definitions[record["column"]] != definition:
            raise ValueError("column ID reused with different name/type: " + record["column"])
        definitions[record["column"]] = definition
        if record["id"] in pending and pending[record["id"]] != record:
            raise ValueError("record ID reused with different content: " + record["id"])
        pending[record["id"]] = record
    aliases, nodes, signatures, operations = {}, {}, {}, {}
    while pending:
        progressed = False
        for record_id in sorted(list(pending)):
            record = pending[record_id]
            raw_parent = record["parent"]
            if raw_parent is not None and raw_parent not in aliases:
                continue
            parent = aliases.get(raw_parent)
            if parent is not None:
                prior = nodes[parent]["record"]
                if any(record[k] != prior[k] for k in ("column", "name", "value_type")):
                    raise ValueError("parent column/name/type mismatch: " + record_id)
            signature = semantic_key(record, parent)
            operation = record["operation"]
            if operation in operations and operations[operation] != signature:
                raise ValueError("operation ID reused with different edit: " + operation)
            operations[operation] = signature
            canonical = signatures.get(signature)
            if canonical is None:
                canonical = record_id
                values = dict(nodes[parent]["values"]) if parent is not None else {}
                values.update(record["changes"])
                nodes[canonical] = {"record": record, "parent": parent, "values": values}
                signatures[signature] = canonical
            aliases[record_id] = canonical
            del pending[record_id]
            progressed = True
        if not progressed:
            raise ValueError("missing parent or cycle: " + ", ".join(sorted(pending)))
    parents = {node["parent"] for node in nodes.values()}
    def lineage(node):
        path = [node["record"]["id"]]
        while node["parent"] is not None:
            node = nodes[node["parent"]]
            path.append(node["record"]["id"])
        return tuple(reversed(path))
    tips = sorted((node for key, node in nodes.items() if key not in parents),
                  key=lambda node: (node["record"]["column"], lineage(node)))
    reserved = {node["record"]["name"] for node in tips}
    used, columns = set(), []
    for node in tips:
        record = node["record"]
        name, suffix = record["name"], 2
        if name in used:
            while record["name"] + "_" + str(suffix) in used | reserved:
                suffix += 1
            name = record["name"] + "_" + str(suffix)
        used.add(name)
        columns.append({"column": record["column"], "revision": record["id"],
                        "name": name, "base_name": record["name"],
                        "value_type": record["value_type"],
                        "values": dict(sorted(node["values"].items()))})
    return {"columns": columns, "aliases": dict(sorted(aliases.items()))}


def encode_record(record, context):
    validate_record(record, context)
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
    return validate_record(json.loads(envelope["payload"]), context)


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
