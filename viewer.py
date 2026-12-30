"""Packs a run into replay.html, one file that opens in any browser."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from .config import Scenario

TEMPLATE = Path(__file__).with_name("viewer.html")
SLOT = '<script type="application/json" id="replay"></script>'


def _ints(values, scale=1.0):
    """Whole numbers keep the file small. Missing values become null."""
    return [int(round(v * scale)) if np.isfinite(v) else None for v in np.asarray(values, float)]


def build_records(truth, looks, history, result, sc: Scenario, title: str, note: str) -> list[dict]:
    """One record per line. Positions are in tens of metres."""
    n, seconds = len(truth["jets"]), len(truth["t"])
    error = np.full((seconds, n), np.nan)
    tracks: dict[int, dict] = {}
    for step in history:
        i = int(step["t"])
        for k, track_id in enumerate(step["id"]):
            x, j = step["x"][k], int(step["jet"][k])
            tr = tracks.setdefault(int(track_id), {"start": i, "rows": [], "jets": Counter()})
            tr["rows"].append((i, *x[:3] / 10, np.linalg.norm(x[3:])))
            tr["jets"][j] += 1
            if j >= 0:
                error[i, j] = np.linalg.norm(x[:3] - truth["pos"][i, j])

    line = {int(p["t"]): p for p in result["per_step"]}
    per_second = lambda key: [line[i][key] if i in line else None for i in range(seconds)]
    records = [{
        "kind": "meta", "title": title, "note": note, "seconds": seconds, "half": sc.half_size / 10,
        "radars": [[r.name, r.x / 10, r.y / 10] for r in sc.radars], "summary": result["summary"],
        "present": per_second("present"), "tracked": per_second("tracked"), "false": per_second("false"),
        "error": [None if e is None else round(e) for e in per_second("mean_error")],
    }]
    for j, jet in enumerate(truth["jets"]):
        p = truth["pos"][:, j]
        records.append({"kind": "jet", "id": jet["jet_id"], "team": jet["team"], "type": jet["profile"],
                        "route": jet["route"], "x": _ints(p[:, 0], 0.1), "y": _ints(p[:, 1], 0.1),
                        "z": _ints(p[:, 2], 0.1), "v": _ints(truth["speed"][:, j]),
                        "m": _ints(truth["mach"][:, j], 100), "g": _ints(truth["g_load"][:, j], 10),
                        "e": _ints(error[:, j])})
    for track_id, tr in tracks.items():
        # A track may skip seconds when no radar looked. Fill those from the last step.
        filled, previous = [], None
        rows = {r[0]: r[1:] for r in tr["rows"]}
        for i in range(tr["start"], max(rows) + 1):
            previous = rows.get(i, previous)
            filled.append(previous)
        a = np.array(filled)
        records.append({"kind": "track", "id": track_id, "jet": tr["jets"].most_common(1)[0][0], "t0": tr["start"],
                        **{key: _ints(a[:, c]) for c, key in enumerate("xyzv")}})
    for look in looks:
        records.append({"kind": "hits", "t": int(look["t"]), "xyz": _ints(look["xyz"].ravel(), 0.1)})
    return records


def to_json(records: list[dict]) -> str:
    return "[\n" + ",\n".join(json.dumps(r, separators=(",", ":")) for r in records) + "\n]\n"


def save(folder: Path, records: list[dict]) -> None:
    text = to_json(records)
    page = TEMPLATE.read_text(encoding="utf-8")
    if SLOT not in page:
        raise RuntimeError("viewer.html has lost its data slot")
    (folder / "replay.json").write_text(text, encoding="utf-8")
    safe = text.replace("<", "\\u003c")  # a name in the data can never close the script tag
    (folder / "replay.html").write_text(page.replace(SLOT, SLOT.replace("></", ">" + safe + "</")), encoding="utf-8")
