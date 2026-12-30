import csv
import json

import numpy as np
import pytest

from jettrack import Radar, Scenario, observe, run, run_tracker, simulate
from jettrack.__main__ import main
from jettrack.config import PROFILES
from jettrack.data import load_adsb, load_looks, load_truth
from jettrack.metrics import score
from jettrack.radar import covariance, to_polar, to_xyz


@pytest.fixture(scope="module")
def default_run(tmp_path_factory):
    folder = tmp_path_factory.mktemp("run")
    return run(Scenario(), folder), folder


# ---- motion
@pytest.mark.parametrize("n", [1, 50, 55, 60])
def test_makes_the_number_of_jets_asked_for(n):
    truth = simulate(Scenario(n_jets=n, duration=5))
    assert truth["pos"].shape == (6, n, 3)
    assert len({j["jet_id"] for j in truth["jets"]}) == n


def test_jets_stay_inside_their_limits(default_run):
    truth = default_run[0]["truth"]
    for i, jet in enumerate(truth["jets"]):
        p = PROFILES[jet["profile"]]
        assert truth["speed"][:, i].min() >= p.min_speed - 1e-6
        assert truth["speed"][:, i].max() <= p.max_speed + 1e-6
        assert truth["g_load"][:, i].max() <= p.max_g + 0.01
    assert truth["pos"][..., 2].min() > 0


def test_velocity_matches_the_change_in_position(default_run):
    truth = default_run[0]["truth"]
    moved = np.linalg.norm(np.diff(truth["pos"], axis=0), axis=2)
    assert np.all(moved <= truth["speed"][:-1] + 15)
    middle = (truth["vel"][1:] + truth["vel"][:-1]) / 2
    assert np.median(np.linalg.norm(np.diff(truth["pos"], axis=0) - middle, axis=2)) < 1


def test_same_seed_same_run_other_seed_other_run():
    a, b, c = (simulate(Scenario(seed=s, duration=30))["pos"] for s in (3, 3, 4))
    assert np.array_equal(a, b) and not np.array_equal(a, c)


# ---- radar
def test_angles_and_positions_convert_both_ways():
    radar = Radar("R", 1000, -2000)
    xyz = np.random.default_rng(0).uniform([-1e5, -1e5, 500], [1e5, 1e5, 14e3], (50, 3))
    assert np.allclose(to_xyz(*to_polar(xyz, radar), radar), xyz)


def test_covariance_matches_real_scatter():
    radar, rng = Radar("R", 0, 0), np.random.default_rng(0)
    r, a, e = 90_000.0, 0.7, 0.08
    n = 200_000
    cloud = to_xyz(r + rng.normal(0, radar.sigma_range, n), a + rng.normal(0, np.radians(radar.sigma_azimuth), n),
                   e + rng.normal(0, np.radians(radar.sigma_elevation), n), radar)
    expected = covariance(np.array([r]), np.array([a]), np.array([e]), radar)[0]
    assert np.allclose(np.cov(cloud.T), expected, atol=0.02 * expected.max())


# ---- tracker
def test_tracks_nearly_all_jets_and_beats_bare_detections(default_run):
    s = default_run[0]["summary"]
    assert s["tracked_percent"] > 98
    assert s["position_error_median_m"] < 0.7 * s["raw_detection_error_median_m"]
    assert s["false_tracks_average"] < 0.5


def test_tracker_never_sees_the_answers(default_run):
    result = default_run[0]
    blind = [{k: look[k] for k in ("t", "xyz", "cov")} for look in result["looks"]]
    again = run_tracker(blind, Scenario())
    assert all(np.array_equal(a["x"], b["x"]) for a, b in zip(again, result["history"]))


def test_false_alarms_alone_make_almost_no_tracks():
    sc = Scenario(n_jets=1, duration=300, false_alarms=8)
    truth = simulate(sc)
    truth["pos"][:] = np.nan
    history = run_tracker(observe(truth, sc), sc)
    assert np.mean([len(step["id"]) for step in history]) < 0.5


# ---- scoring
def test_score_notices_swaps_misses_and_false_tracks():
    t = np.arange(20.0)
    pos = np.zeros((20, 2, 3))
    pos[:, 1, 0] = 50_000
    truth = {"t": t, "pos": pos, "speed": np.zeros((20, 2)), "mach": np.zeros((20, 2)), "g_load": np.ones((20, 2))}

    def step(i, ids, xs):
        x = np.zeros((len(ids), 6))
        x[:, 0] = xs
        return {"t": float(i), "id": np.array(ids), "x": x}

    good = score(truth, [step(i, [1, 2], [100, 50_000]) for i in range(20)])["summary"]
    assert (good["tracked_percent"], good["track_id_changes"], good["false_tracks_average"]) == (100, 0, 0)
    assert good["position_error_median_m"] == 50
    swapped = score(truth, [step(i, [1, 2] if i < 10 else [2, 1], [0, 50_000]) for i in range(20)])["summary"]
    assert swapped["track_id_changes"] == 2
    lost = score(truth, [step(i, [1, 9], [0, 20_000]) for i in range(20)])["summary"]
    assert (lost["tracked_percent"], lost["false_tracks_average"]) == (50, 1)


# ---- files
def test_saved_files_give_the_same_result_again(default_run):
    result, folder = default_run
    looks, sc = load_looks(folder)
    again = score(load_truth(folder), run_tracker(looks, sc))["summary"]
    assert again["tracked_percent"] == pytest.approx(result["summary"]["tracked_percent"], abs=0.2)
    assert again["position_error_median_m"] == pytest.approx(result["summary"]["position_error_median_m"], abs=1)


def test_replay_page_holds_the_data_and_a_name_cannot_break_it(tmp_path):
    sc = Scenario(n_jets=4, duration=30)
    truth = simulate(sc)
    truth["jets"][0]["jet_id"] = "</script><b>x"
    run(sc, tmp_path, truth)
    page = (tmp_path / "replay.html").read_text(encoding="utf-8")
    assert page.count("</script>") == 2 and "</script><b>" not in page
    records = json.loads((tmp_path / "replay.json").read_text(encoding="utf-8"))
    assert records[0]["kind"] == "meta" and sum(r["kind"] == "jet" for r in records) == 4


def test_reads_recorded_flights_and_ignores_a_bad_height(tmp_path):
    path = tmp_path / "flights.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["time", "icao24", "lat", "lon", "callsign", "onground", "geoaltitude"])
        for k in range(20):
            height = 14_000 if k == 9 else 10_000
            w.writerow([1000 + 10 * k, "abc123", 51 + 0.02 * k, 0.5, "TEST1 ", "False", height])
            w.writerow([1000 + 10 * k, "ffffff", 51, 0.5, "TAXI", "True", 0])
        w.writerow([1010, "abc123", "", "", "TEST1", "False", ""])
    truth = load_adsb(path, Scenario())
    assert [j["jet_id"] for j in truth["jets"]] == ["TEST1"]
    assert np.nanmax(truth["pos"][..., 2]) == pytest.approx(10_000)
    assert np.nanmedian(truth["speed"]) == pytest.approx(0.002 * 111_320, rel=0.01)


# ---- command line
def test_wrong_settings_give_a_clear_message(tmp_path, capsys):
    bad = tmp_path / "bad.json"
    bad.write_text('{"n_jet": 50}')
    assert main(["run", "--scenario", str(bad), "--out", str(tmp_path)]) == 1
    assert "n_jet" in capsys.readouterr().err
    assert main(["adsb", str(tmp_path / "nothing.csv")]) == 1
    with pytest.raises(ValueError):
        Scenario(p_detect=0)


@pytest.mark.parametrize("name", ["default", "calm", "hard"])
def test_scenario_files_load(name):
    from pathlib import Path

    sc = Scenario.load(Path(__file__).parents[1] / "scenarios" / f"{name}.json")
    assert 50 <= sc.n_jets <= 60
