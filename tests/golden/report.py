"""Summaries of golden runs (tests/golden/harness.py reports).

    python -m tests.golden.report summary <dir>            # one row per model
    python -m tests.golden.report compare <dir_a> <dir_b>  # same model, two environments

``compare`` gives, per model, the cases that changed verdict and the largest absolute
difference between the values obtained in both environments (numbers only, nested dicts walked).
"""
from __future__ import annotations

import json
import sys
from pathlib import Path


def _load(directory: str) -> dict[str, dict]:
    return {p.stem: json.loads(p.read_text(encoding="utf-8"))
            for p in sorted(Path(directory).glob("*.json")) if not p.name.endswith(".partial.json")}


def _short(event: dict) -> str:
    message = " ".join(event["message"].split())
    return f"{event['level']}: {message[:110]}{'…' if len(message) > 110 else ''} (x{event['count']})"


def summary(directory: str) -> str:
    """Markdown table: cases, load, Python, key libraries and version warnings per model."""
    rows = ["| Modelo | Python | Casos OK/total | Carga (s) | Avisos de versión |",
            "|---|---|---|---|---|"]
    for model_id, rep in _load(directory).items():
        warns = rep["version_warnings"]
        text = "<br>".join(_short(w) for w in warns[:6]) or "—"
        if len(warns) > 6:
            text += f"<br>… y {len(warns) - 6} más"
        status = "NO CARGA" if rep["load_error"] else f"{rep['cases_ok']}/{rep['cases_total']}"
        rows.append(f"| {model_id} | {rep['environment']['python']} | {status} | "
                    f"{rep['load_seconds']} | {text} |")
    return "\n".join(rows)


def _max_diff(a, b) -> float | None:
    if isinstance(a, dict) and isinstance(b, dict):
        diffs = [_max_diff(a[k], b[k]) for k in a.keys() & b.keys()]
        diffs = [d for d in diffs if d is not None]
        return max(diffs) if diffs else None
    if isinstance(a, list) and isinstance(b, list) and len(a) == len(b):
        diffs = [d for d in (_max_diff(x, y) for x, y in zip(a, b)) if d is not None]
        return max(diffs) if diffs else None
    if isinstance(a, bool) or isinstance(b, bool):
        return None if a == b else float("inf")
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(float(a) - float(b))
    return None if a == b else float("inf")


def compare(dir_a: str, dir_b: str) -> str:
    """Markdown table comparing the same models run in two environments."""
    runs_a, runs_b = _load(dir_a), _load(dir_b)
    rows = ["| Modelo | A: OK/total | B: OK/total | Veredictos cambiados | Máx. dif. obtenido | "
            "Avisos versión A → B |", "|---|---|---|---|---|---|"]
    for model_id in sorted(runs_a.keys() & runs_b.keys()):
        a, b = runs_a[model_id], runs_b[model_id]
        cases_b = {c["id"]: c for c in b["cases"]}
        changed, diff = [], 0.0
        for case in a["cases"]:
            other = cases_b.get(case["id"])
            if other is None:
                continue
            if other["ok"] != case["ok"]:
                changed.append(case["id"])
            d = _max_diff(case["obtained"], other["obtained"])
            diff = max(diff, d or 0.0)
        rows.append(
            f"| {model_id} | {a['cases_ok']}/{a['cases_total']} | {b['cases_ok']}/{b['cases_total']} | "
            f"{', '.join(changed) or '—'} | {diff:.3g} | "
            f"{len(a['version_warnings'])} → {len(b['version_warnings'])} |")
    only = sorted(runs_a.keys() ^ runs_b.keys())
    if only:
        rows.append(f"\nSolo en una de las dos carpetas: {', '.join(only)}")
    return "\n".join(rows)


if __name__ == "__main__":
    command, *paths = sys.argv[1:]
    print(summary(*paths) if command == "summary" else compare(*paths))
