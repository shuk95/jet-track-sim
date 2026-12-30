"""Try your own tracking idea on the sample data and compare the scores.

    python examples/your_own_tracker.py

Change MyTracker below. It only has to offer step(t, positions, covariances).
"""
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from jettrack.data import load_looks, load_truth  # noqa: E402
from jettrack.metrics import score  # noqa: E402
from jettrack.tracker import Tracker  # noqa: E402


class MyTracker(Tracker):
    """Example idea: expect hard turns sideways, but gentler changes in height."""

    def predict(self, dt):
        before = self.P.copy()
        super().predict(dt)
        F = np.eye(6)
        F[:3, 3:] = dt * np.eye(3)
        calm = F @ before @ F.T
        noise = self.P - calm
        noise[:, [2, 5]] *= 0.3
        noise[:, :, [2, 5]] *= 0.3
        self.P = calm + noise


looks, scenario = load_looks(ROOT / "data" / "sample")
truth = load_truth(ROOT / "data" / "sample")
for name, kind in (("built-in", Tracker), ("mine", MyTracker)):
    tracker = kind(scenario)
    history = [tracker.step(look["t"], look["xyz"], look["cov"]) for look in looks]
    s = score(truth, history)["summary"]
    print(f"{name:<10} tracked {s['tracked_percent']} %, typical error {s['position_error_median_m']} m, "
          f"false tracks {s['false_tracks_average']}, number changes {s['track_id_changes']}")
