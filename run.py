"""Runs the whole chain: motion, radar, tracker, score, files, replay page."""
from __future__ import annotations

import json
from pathlib import Path

from . import data, viewer
from .config import Scenario
from .metrics import raw_error, score
from .motion import simulate
from .radar import observe
from .tracker import run_tracker


def run(sc: Scenario, out: str | Path = "out", truth: dict | None = None, title: str | None = None) -> dict:
    """Run a scenario, write every file into `out` and return the results."""
    simulated = truth is None
    truth = simulate(sc) if simulated else truth
    looks = observe(truth, sc)
    history = run_tracker(looks, sc)
    result = score(truth, history)
    result["summary"]["raw_detection_error_median_m"] = raw_error(truth, looks)

    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    data.save_truth(out / "truth.csv", truth)
    data.save_detections(out / "detections.csv", looks, truth)
    data.save_tracks(out / "tracks.csv", history, truth)
    source = "simulated by jettrack" if simulated else "recorded civil flights supplied by the user"
    (out / "metadata.json").write_text(
        json.dumps({"source": source, "summary": result["summary"], "scenario": sc.to_dict()}, indent=2) + "\n",
        encoding="utf-8")
    note = "Simulated data. No real aircraft, radar or place." if simulated else "Recorded civil flights with dummy radar data."
    records = viewer.build_records(truth, looks, history, result, sc, title or f"{len(truth['jets'])} dummy jets", note)
    viewer.save(out, records)
    return {"truth": truth, "looks": looks, "history": history, **result}
