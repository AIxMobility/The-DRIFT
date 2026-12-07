import numpy as np
import pandas as pd

from analysis.corridor_speed import NOMINAL_MPP, fit_fps, frame_speeds


def _track(fps, speed_ms=20.0, n=60):
    """Straight track at constant speed with HH:MM:SS.mmm timestamps."""
    frame = np.arange(1, n + 1)
    sec = 7 * 3600 + frame / fps
    ts = pd.to_datetime(sec, unit="s").strftime("%H:%M:%S.%f").str[:-3]
    x = 100 + frame * speed_ms / fps / NOMINAL_MPP
    return pd.DataFrame({"track_id": 1.0, "frame": frame, "center_x": x, "center_y": 500.0,
                         "lane": "A1", "timestamp": ts})


def _speeds(df):
    sec = pd.to_timedelta(df["timestamp"]).dt.total_seconds()
    fps, _ = fit_fps(df["frame"], sec)
    out, counts = frame_speeds(df, NOMINAL_MPP, fps)
    return fps, out, counts


def test_speed_uses_timestamp_frame_rate():
    fps30, s30, _ = _speeds(_track(29.97))
    fps60, s60, _ = _speeds(_track(59.94))
    assert abs(fps30 - 29.97) < 0.01 and abs(fps60 - 59.94) < 0.02
    np.testing.assert_allclose(s30["speed_kmh"], 72.0, rtol=1e-3)
    np.testing.assert_allclose(s60["speed_kmh"], 72.0, rtol=1e-3)


def test_200_kmh_cut_and_frame_gaps():
    df = _track(29.97)
    df.loc[df["frame"] == 30, "center_x"] += 3.0 / NOMINAL_MPP  # +3 m in one frame: > 200 km/h both ways
    df = df[df["frame"] != 45]  # frame gap: pair 44->46 must be dropped
    _, out, counts = _speeds(df)
    assert out["speed_kmh"].max() <= 200.0
    assert counts["over_max_dropped"] == 2  # into and out of the jump
    assert counts["gap_pairs_dropped"] == 1
    assert 46 not in set(out["frame"]) and 30 not in set(out["frame"])
