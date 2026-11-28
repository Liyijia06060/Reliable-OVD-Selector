"""Strict JSON I/O, immutable output directories and reproducible resource identities."""

from pathlib import Path
from datetime import datetime, timezone
import hashlib
import json
import os
import uuid


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_rows(path):
    p = Path(path)
    with p.open(encoding="utf-8-sig") as f:
        if p.suffix == ".jsonl":
            return [json.loads(line) for line in f if line.strip()]
        rows = json.load(f)
    if not isinstance(rows, list):
        raise ValueError(f"Expected JSON list: {p}")
    return rows


def write_json(path, value):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_name(p.name + "." + uuid.uuid4().hex + ".tmp")
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    os.replace(temp, p)


def write_rows(path, rows):
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if p.suffix != ".jsonl":
        return write_json(p, rows)
    temp = p.with_name(p.name + "." + uuid.uuid4().hex + ".tmp")
    with temp.open("w", encoding="utf8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, allow_nan=False) + "\n")
    os.replace(temp, p)


def new_run(root, name):
    p = Path(root) / name / (datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8])
    p.mkdir(parents=True, exist_ok=False)
    return p


def exclusive_directory(path):
    p = Path(path)
    if p.exists() and any(p.iterdir()):
        raise FileExistsError(f"Refusing to overwrite nonempty output: {p}")
    p.mkdir(parents=True, exist_ok=True)
    return p
