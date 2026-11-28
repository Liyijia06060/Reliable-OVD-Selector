"""Read explicitly supplied local results; no benchmark results are bundled."""

from pathlib import Path
import csv
import json
from ..utils.io import sha256


def collect(root):
    if not root:
        raise ValueError("Benchmark results are not distributed; supply --history or paths.history for your local results")
    root = Path(root)
    if not root.exists():
        raise FileNotFoundError(root)
    if root.is_file():
        return json.loads(root.read_text(encoding="utf8"))
    records = []
    for p in sorted(root.rglob("summary.json")):
        # Only explicit experiment/result roots should be passed; never scan user tool caches.
        if any(x in {".venv", "_env", "node_modules", "hf_cache", "GPT codex"} for x in p.relative_to(root).parts):
            continue
        data = json.loads(p.read_text(encoding="utf8"))
        numeric = {k: v for k, v in data.items() if isinstance(v, (int, float, bool)) or v is None}
        if isinstance(data.get("results"), dict):
            numeric.update({k: v for k, v in data["results"].items() if isinstance(v, (int, float))})
        records.append(
            {
                "status": "historical_run",
                "source": p.relative_to(root).as_posix(),
                "sha256": sha256(p),
                "metrics": numeric,
            }
        )
    return records


def compare(paths):
    records = []
    for path in paths:
        p = Path(path)
        data = json.loads(p.read_text(encoding="utf8"))
        records.append({"source": str(p), "sha256": sha256(p), "data": data})
    return records


def write_csv(path, rows):
    fields = sorted({k for r in rows for k in r})
    with Path(path).open("w", encoding="utf8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
