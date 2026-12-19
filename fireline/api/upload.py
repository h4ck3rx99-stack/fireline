"""CSV upload -> same schema-driven cleaning path as the twist (fireline.data.clean).

Runs in a throw-away temp dir with a temp copy of schema.yaml: never writes data/processed,
data/raw or fireline/config/schema.yaml.
"""
from __future__ import annotations

import io
import json
import re
import tempfile
from pathlib import Path
from typing import Any

import pandas as pd

from fireline.api.validate import ScenarioError

MAX_UPLOAD_BYTES = 20 * 1024 * 1024
KINDS = ("terrain", "weather")


def ingest_upload(kind: str, filename: str, content: str, mapping: dict[str, str] | None) -> dict[str, Any]:
    from fireline.data import clean

    if kind not in KINDS:
        raise ScenarioError(f"kind must be one of {list(KINDS)} (FIRMS uploads are not supported in the live builder)")
    if not isinstance(content, str) or not content.strip():
        raise ScenarioError("uploaded file is empty")
    if len(content.encode("utf-8", "ignore")) > MAX_UPLOAD_BYTES:
        raise ScenarioError(f"file too large (limit {MAX_UPLOAD_BYTES // 1024 // 1024} MB)")
    mapping = mapping or {}
    safe = re.sub(r"[^A-Za-z0-9_.-]", "_", Path(str(filename)).name)[:80] or "upload.csv"
    try:
        head = pd.read_csv(io.StringIO(content), nrows=5)
    except Exception as exc:  # noqa: BLE001
        raise ScenarioError(f"could not parse CSV: {exc}") from exc
    cols = [str(c) for c in head.columns]

    schema = clean.read_schema()
    spec = schema[kind]
    canonical = set(spec["columns"]) | set(spec.get("fraction_columns") or {})
    bad = sorted(set(mapping) - canonical)
    if bad:
        raise ScenarioError(f"mapping names unknown canonical columns {bad}; valid: {sorted(canonical)}")
    for canon, col in mapping.items():
        if col not in cols:
            raise ScenarioError(f"mapping {canon!r} -> {col!r}: column not in file. File columns: {cols}")
    spec["file"] = safe
    for canon, col in mapping.items():
        if canon in spec["columns"]:
            spec["columns"][canon] = col
        else:
            spec["fraction_columns"][canon] = col

    with tempfile.TemporaryDirectory(prefix="fireline_upload_") as tmp:
        tmp_p = Path(tmp)
        (tmp_p / safe).write_text(content, encoding="utf-8")
        (tmp_p / "schema.json").write_text(json.dumps(schema), encoding="utf-8")
        report_path = tmp_p / "report.json"
        try:
            df = (clean.clean_terrain if kind == "terrain" else clean.clean_weather)(tmp_p, tmp_p / "schema.json", report_path)
        except ValueError as exc:
            raise ScenarioError(f"schema mapping failed: {exc}. File columns: {cols}. "
                                "Send a 'mapping' of canonical -> file column to fix it.") from exc
        except Exception as exc:  # noqa: BLE001
            raise ScenarioError(f"could not clean {kind} file: {type(exc).__name__}: {exc}") from exc
        report = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {}
    return {
        "ok": True,
        "kind": kind,
        "filename": safe,
        "rows_out": int(len(df)),
        "file_columns": cols,
        "mapping_used": {c: spec["columns"].get(c) for c in spec["columns"]},
        "report": report.get(f"{kind}_cleaning", report),
    }
