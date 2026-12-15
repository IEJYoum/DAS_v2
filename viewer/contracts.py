"""Version-one record/context contracts shared with engine/contracts.js."""
from __future__ import annotations

import math
import re
from datetime import datetime, timezone

MAX_NUMBER = 2**53 - 1
RECORD_FIELDS = {
    "contract", "version", "id", "operation", "dataset", "cell_index_rev",
    "column", "name", "value_type", "parent", "scope", "changes", "by", "at",
}


def text(value, label, *, opaque=False):
    if not isinstance(value, str) or not value or not value.strip():
        raise ValueError(label + " must be nonempty text")
    value.encode("utf-8")
    if opaque and not re.fullmatch(r"[A-Za-z0-9_-]{1,128}", value):
        raise ValueError(label + " must be an opaque safe identifier")
    return value


def validate_context(context):
    fields = {"contract", "version", "dataset", "cell_index_rev", "scenes"}
    if not isinstance(context, dict) or set(context) != fields:
        raise ValueError("context fields do not match")
    if context["contract"] != "dasv.context" or type(context["version"]) is not int or context["version"] != 1:
        raise ValueError("unsupported context contract/version")
    text(context["dataset"], "dataset")
    text(context["cell_index_rev"], "cell_index_rev")
    if not isinstance(context["scenes"], dict) or not context["scenes"]:
        raise ValueError("context needs explicit scenes")
    seen = set()
    for scene, ids in context["scenes"].items():
        text(scene, "scene")
        if not isinstance(ids, list) or not ids:
            raise ValueError("scene needs a nonempty obs-ID array")
        for obs in ids:
            text(obs, "obs ID")
            if obs in seen:
                raise ValueError("duplicate obs ID: " + obs)
            seen.add(obs)
    return context


def validate_record(record, context, *, allow_external=False):
    validate_context(context)
    if not isinstance(record, dict) or set(record) != RECORD_FIELDS:
        raise ValueError("record fields do not match")
    if record["contract"] != "dasv.record" or type(record["version"]) is not int or record["version"] != 1:
        raise ValueError("unsupported record contract/version")
    for key in ("id", "operation", "column"):
        text(record[key], key, opaque=True)
    if record["id"].startswith("built_"):
        raise ValueError("built_ record IDs are reserved for source revisions")
    for key in ("name", "by", "at"):
        text(record[key], key)
    if record["dataset"] != context["dataset"]:
        raise ValueError("record has incompatible dataset")
    text(record["cell_index_rev"], "cell_index_rev")
    publication_time(record["at"])
    if record["parent"] is not None:
        text(record["parent"], "parent", opaque=True)
    if record["parent"] == record["id"]:
        raise ValueError("record cannot parent itself")
    kind = record["value_type"]
    if kind not in ("text", "number", "boolean"):
        raise ValueError("unsupported value_type")
    scope = record["scope"]
    if (not isinstance(scope, list) or not scope or any(not isinstance(s, str) for s in scope)
            or len(set(scope)) != len(scope)):
        raise ValueError("scope must contain distinct scenes")
    allowed = set()
    for scene in scope:
        text(scene, "scope scene")
        if not allow_external and scene not in context["scenes"]:
            raise ValueError("unknown scope scene: " + str(scene))
        allowed.update(context["scenes"].get(scene, []))
    loaded = {obs for ids in context["scenes"].values() for obs in ids}
    if not isinstance(record["changes"], dict) or not record["changes"]:
        raise ValueError("record needs explicit changes")
    for obs, value in record["changes"].items():
        text(obs, "obs ID")
        if obs not in allowed and (not allow_external or obs in loaded):
            raise ValueError("unknown/out-of-scope obs ID: " + str(obs))
        if value is None:
            continue  # Explicit unset; an absent key means unchanged.
        valid = (
            (kind == "text" and isinstance(value, str))
            or (kind == "boolean" and type(value) is bool)
            or (kind == "number" and type(value) in (int, float)
                and abs(value) <= MAX_NUMBER and math.isfinite(value))
        )
        if not valid:
            raise ValueError("invalid " + kind + " value for " + obs)
        if isinstance(value, str):
            value.encode("utf-8")
    return record


def publication_time(value):
    """UTC milliseconds for display ordering only, never record identity."""
    text(value, "at")
    if not re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d(?:\.\d{1,3})?Z", value):
        raise ValueError("at must be an ISO UTC timestamp with at most milliseconds")
    try:
        delta = datetime.fromisoformat(value.replace("Z", "+00:00")) - datetime(1970, 1, 1, tzinfo=timezone.utc)
        return (delta.days * 86400 + delta.seconds) * 1000 + delta.microseconds // 1000
    except ValueError as exc:
        raise ValueError("invalid at timestamp") from exc


def validate_bases(bases):
    if not isinstance(bases, list):
        raise ValueError("built bases must be an array")
    seen, definitions = set(), {}
    for base in bases:
        if not isinstance(base, dict) or set(base) != {"column", "name", "value_type", "revision"}:
            raise ValueError("invalid built base fields")
        text(base["column"], "column", opaque=True)
        text(base["name"], "name")
        if base["value_type"] not in ("text", "number", "boolean"):
            raise ValueError("unsupported value_type")
        if not isinstance(base["revision"], str) or not re.fullmatch(r"built_[0-9a-f]{64}", base["revision"]):
            raise ValueError("invalid built revision")
        if base["revision"] in seen:
            raise ValueError("duplicate built revision")
        seen.add(base["revision"])
        definition=(base["name"],base["value_type"])
        if base["column"] in definitions and definitions[base["column"]]!=definition:
            raise ValueError("inconsistent built column definition")
        definitions[base["column"]]=definition
    return bases
