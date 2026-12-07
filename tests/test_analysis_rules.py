"""Manuscript rules in analysis/: lane-change persistence and TTC filters."""

import numpy as np
import pandas as pd
import pytest

from analysis.derive import centered_time_mean, parse_time_seconds
from analysis.lane_change import detect_lane_changes
from analysis.ttc import TTCConfig, boundary_masks, compute_ttc, filter_ttc, tukey_bounds


def clock(frames, fps):
    """ms-rounded wall-clock strings, as in the DRIFT CSV ``timestamp`` column."""
    out = []
    for f in frames:
        t = 7 * 3600 + 35 * 60 + f / fps
        out.append(f"{int(t // 3600):02d}:{int(t % 3600 // 60):02d}:{t % 60:06.3f}")
    return out


def track(lanes, fps=29.97, track_id=1):
    frames = np.arange(len(lanes))
    return pd.DataFrame({
        "track_id": track_id, "frame": frames, "lane": lanes,
        "center_x": frames * 10.0, "center_y": 0.0, "timestamp": clock(frames, fps),
    })


# ---- lane change -----------------------------------------------------------

def test_short_oscillation_rejected():
    assert detect_lane_changes(track(["A1"] * 20 + ["A2"] * 3 + ["A1"] * 20)).empty


def test_half_second_runs_accepted_at_both_rates():
    ev = detect_lane_changes(track(["A1"] * 15 + ["A2"] * 15))
    assert len(ev) == 1 and ev.loc[0, "frame"] == 15
    assert (ev.loc[0, "old_lane"], ev.loc[0, "new_lane"], ev.loc[0, "zone"]) == ("A1", "A2", "A")
    assert detect_lane_changes(track(["A1"] * 14 + ["A2"] * 15)).empty
    assert len(detect_lane_changes(track(["C3"] * 30 + ["C4"] * 30, fps=59.94))) == 1
    assert detect_lane_changes(track(["C3"] * 29 + ["C4"] * 30, fps=59.94)).empty
    assert len(detect_lane_changes(track(["crossroads1"] * 15 + ["crossroads2"] * 15))) == 1


def test_prefix_change_and_missing_lane_rejected():
    assert detect_lane_changes(track(["A1"] * 20 + ["B2"] * 20)).empty
    assert detect_lane_changes(track(["A1"] * 20 + [None] + ["A2"] * 20)).empty
    assert detect_lane_changes(track(["A1"] * 20 + ["safe"] * 20)).empty


def test_tracks_in_different_videos_are_separate():
    a = track(["A1"] * 20).assign(source="drone_1")
    b = track(["A2"] * 20).assign(source="drone_2")
    assert detect_lane_changes(pd.concat([a, b], ignore_index=True)).empty


# ---- time base -------------------------------------------------------------

def test_fitted_clock_and_time_based_smoothing():
    df = track(["A1"] * 600, fps=59.94)
    t = parse_time_seconds(df).to_numpy()
    assert np.allclose(np.diff(t), 1 / 59.94, atol=1e-6)
    # 0.5 s centred window: 29 rows at 59.94 fps, 15 rows at 29.97 fps.
    spike = np.zeros(600)
    spike[300] = 1.0
    assert centered_time_mean(np.zeros(600), t, spike, 0.25)[300] == pytest.approx(1 / 29)
    t30 = np.arange(100) / 29.97
    spike30 = np.zeros(100)
    spike30[50] = 1.0
    assert centered_time_mean(np.zeros(100), t30, spike30, 0.25)[50] == pytest.approx(1 / 15)

# ---- TTC -------------------------------------------------------------------

def gap(dx, dvx):
    d = pd.DataFrame({"prec_dx": dx, "prec_dy": 0.0, "prec_dvx": dvx, "prec_dvy": 0.0})
    d["prec_dist"] = d["prec_dx"].abs()
    return compute_ttc(d)



def test_approaching_only_and_definition_a():
    out = gap([10.0, 10.0, 10.0], [-2.0, 2.0, 0.0])
    assert out.loc[0, "ttc"] == pytest.approx(5.0)  # -|r|^2/(r.dv) = -100/-20
    assert out.loc[1:, "ttc"].isna().all()
    assert np.isnan(out.loc[1, "ttc_raw"])


def test_two_metre_exclusion_and_range():
    out = gap([2.0, 2.01, 30.0], [-1.0, -1.0, -1.0])
    assert np.isnan(out.loc[0, "ttc"])           # <= 2 m dropped
    assert out.loc[1, "ttc"] == pytest.approx(2.01)
    assert np.isnan(out.loc[2, "ttc"])           # 30 s > 10 s


def test_tukey_bounds():
    lo, hi = tukey_bounds(np.array([1.0, 2.0, 3.0, 4.0, 5.0]))
    assert (lo, hi) == pytest.approx((-1.0, 7.0))  # Q1=2, Q3=4, IQR=2


def test_boundary_filters():
    fps = 29.97
    n = 120
    t = np.arange(n) / fps
    leaders = [pd.DataFrame({"track_id": k, "frame": np.arange(n), "time_s": t, "preceding_id": np.nan})
               for k in (2, 3)]
    pid = np.r_[np.full(60, 2.0), np.full(60, 3.0)]  # leader switches at frame 60
    follower = pd.DataFrame({"track_id": 1, "frame": np.arange(n), "time_s": t, "preceding_id": pid})
    df = pd.concat([*leaders, follower], ignore_index=True)
    track_ok, link_ok = boundary_masks(df, TTCConfig())
    f = df["track_id"] == 1
    # 0.5 s edge: frames 0-14 and 105-119 dropped (15/29.97 s = 0.5005 s kept).
    assert df.loc[f & track_ok, "frame"].agg(["min", "max"]).tolist() == [15, 104]
    # Link runs 0-59 and 60-119: first/last five frames of each dropped.
    kept = set(df.loc[f & link_ok, "frame"])
    assert kept == set(range(5, 55)) | set(range(65, 115))


def test_filter_counts_monotone():
    fps = 29.97
    n = 90
    t = np.arange(n) / fps
    lead = pd.DataFrame({"track_id": 2, "frame": np.arange(n), "time_s": t,
                         "preceding_id": np.nan, "prec_dx": np.nan})
    fol = pd.DataFrame({"track_id": 1, "frame": np.arange(n), "time_s": t,
                        "preceding_id": 2.0, "prec_dx": np.linspace(30, 1, n)})
    df = pd.concat([lead, fol], ignore_index=True)
    df["prec_dy"] = 0.0
    df["prec_dist"] = df["prec_dx"].abs()
    df["prec_dvx"] = np.where(df["track_id"] == 1, -10.0, np.nan)
    df["prec_dvy"] = 0.0
    kept, counts = filter_ttc(compute_ttc(df))
    seq = [counts[k] for k in ("pair_observations", "after_track_edge", "after_link_edge",
                               "after_distance_gt_2m", "approaching", "after_ttc_0_10s", "after_tukey")]
    assert seq == sorted(seq, reverse=True) and seq[0] == n
    assert (kept["prec_dist"] > 2).all() and kept["ttc"].between(0, 10).all()
