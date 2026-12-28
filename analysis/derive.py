"""Derive analysis-ready columns from the raw published DRIFT schema.

The DRIFT dataset on Hugging Face (``Hj-Lee/The-DRIFT``) ships raw
per-frame detections::

    track_id, frame, center_x, center_y, ..., lane,
    preceding_id, following_id, timestamp

The analyses additionally need metric positions, velocities, speeds, and
the gap to the preceding vehicle. This module derives all of them:

- ``time_s``      seconds from the ``HH:MM:SS.mmm`` timestamp, linearly
                  fitted against ``frame`` per video so ms rounding is
                  removed and the native rate (29.97 or 59.94 fps) is kept
                  (falls back to ``frame / fps``)
- ``X``, ``Y``    metric positions (``center_x/y`` x the site scale)
- ``vx``, ``vy``  smoothed finite-difference velocities (m/s)
- ``speed_kmh``   speed magnitude
- ``prec_*``      distance / relative-velocity components to the
                  preceding vehicle, via ``preceding_id``

Every step is skipped when the target columns already exist, so the same
``prepare()`` call also accepts the fully processed (sync) exports.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .corridor_speed import NOMINAL_MPP
from .io import site_mpp


@dataclass
class DeriveConfig:
    """Parameters for deriving kinematics from raw detections."""

    meters_per_pixel: float | None = None  # None: site scale from the ``site`` column
    fps: float = 29.97                        # used only when timestamps are absent
    smooth_window_s: float = 0.5              # centred rolling-mean window (seconds)


def track_keys(df: pd.DataFrame) -> list:
    """Columns identifying one track; ``source`` (video file) when present,
    because ``track_id`` values repeat across the CSVs of one site."""
    return ["source", "track_id"] if "source" in df.columns else ["track_id"]


def _fit_frame_clock(df: pd.DataFrame, seconds: pd.Series) -> pd.Series:
    """Replace ms-rounded wall-clock seconds by a per-video linear fit on frame."""
    out = seconds.to_numpy(dtype=float).copy()
    frames = df["frame"].to_numpy(dtype=float)
    groups = (df.groupby("source", sort=False).indices.values()
              if "source" in df.columns else [np.arange(len(df))])
    for idx in groups:
        ok = np.isfinite(out[idx])
        if np.unique(frames[idx][ok]).size < 2:
            continue
        slope, intercept = np.polyfit(frames[idx][ok], out[idx][ok], 1)
        out[idx] = intercept + slope * frames[idx]
    return pd.Series(out, index=df.index)


def parse_time_seconds(df: pd.DataFrame, fps: float = 29.97) -> pd.Series:
    """Return a numeric time column in seconds.

    Priority: existing ``time_s`` > ``timestamp`` (numeric or
    ``HH:MM:SS.mmm``, fitted linearly on ``frame`` per video) >
    ``frame / fps``. The global minimum is subtracted so videos of one
    site stay on a common wall clock.
    """
    if "time_s" in df.columns:
        return df["time_s"]
    if "timestamp" in df.columns:
        ts = df["timestamp"]
        if pd.api.types.is_numeric_dtype(ts):
            seconds = ts.astype(float)
        else:
            seconds = pd.to_timedelta(ts, errors="coerce").dt.total_seconds()
        if seconds.notna().any():
            if "frame" in df.columns:
                seconds = _fit_frame_clock(df, seconds)
            return seconds - seconds.min()
    return df["frame"] / fps


def frame_period_s(df: pd.DataFrame) -> pd.Series:
    """Per-row frame period (s) of the row's video, from ``time_s`` vs ``frame``."""
    by = df.groupby("source") if "source" in df.columns else df.groupby(np.zeros(len(df)))
    span_t = by["time_s"].transform("max") - by["time_s"].transform("min")
    span_f = by["frame"].transform("max") - by["frame"].transform("min")
    return span_t / span_f.where(span_f > 0)


def centered_time_mean(
    group: np.ndarray, t: np.ndarray, values: np.ndarray, half_window_s: float
) -> np.ndarray:
    """NaN-aware mean of ``values`` over ``|t' - t| <= half_window_s`` within
    the same ``group``; rows must be sorted by (group, t)."""
    if len(t) == 0:
        return values.astype(float)
    t0 = t - np.nanmin(t)
    key = group * (np.nanmax(t0) + 4.0 * half_window_s + 1.0) + t0
    eps = 1e-9
    lo = np.searchsorted(key, key - half_window_s - eps, side="left")
    hi = np.searchsorted(key, key + half_window_s + eps, side="right")
    ok = np.isfinite(values)
    csum = np.concatenate([[0.0], np.cumsum(np.where(ok, values, 0.0))])
    cnt = np.concatenate([[0], np.cumsum(ok)])
    n = cnt[hi] - cnt[lo]
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(n > 0, (csum[hi] - csum[lo]) / n, np.nan)


def add_kinematics(
    df: pd.DataFrame, config: DeriveConfig = DeriveConfig()
) -> pd.DataFrame:
    """Add ``X, Y, vx, vy, speed_kmh`` derived from pixel positions.

    Velocities are centered finite differences of the metric positions
    over ``time_s``, smoothed per track with a centred rolling mean of
    ``smooth_window_s`` seconds (15 frames at 29.97 fps, 29 at 59.94 fps)
    to suppress detection jitter. Columns that already exist are left
    untouched.
    """
    df = df.copy()
    if "time_s" not in df.columns:
        df["time_s"] = parse_time_seconds(df, config.fps)
    if "X" not in df.columns or "Y" not in df.columns:
        mpp = config.meters_per_pixel
        if mpp is None:
            mpp = site_mpp(df["site"]) if "site" in df.columns else NOMINAL_MPP
        df["X"] = df["center_x"] * mpp
        df["Y"] = df["center_y"] * mpp

    if "vx" not in df.columns or "vy" not in df.columns:
        keys = track_keys(df)
        df = df.sort_values([*keys, "frame"]).reset_index(drop=True)
        vx = np.full(len(df), np.nan)
        vy = np.full(len(df), np.nan)
        time_s = df["time_s"].to_numpy(dtype=float)
        for idx in df.groupby(keys).indices.values():
            if len(idx) < 3:
                continue
            t = time_s[idx]
            if np.any(np.diff(t) <= 0):
                t = df["frame"].to_numpy(dtype=float)[idx] / config.fps
            vx[idx] = np.gradient(df["X"].to_numpy()[idx], t)
            vy[idx] = np.gradient(df["Y"].to_numpy()[idx], t)
        group = df.groupby(keys, sort=True).ngroup().to_numpy()
        half = config.smooth_window_s / 2.0
        df["vx"] = centered_time_mean(group, time_s, vx, half)
        df["vy"] = centered_time_mean(group, time_s, vy, half)

    if "speed_kmh" not in df.columns:
        df["speed_kmh"] = np.hypot(df["vx"], df["vy"]) * 3.6
    return df


def add_preceding_gap(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``prec_dx/dy/dist/dvx/dvy`` using the ``preceding_id`` column.

    Positions and velocities of the preceding vehicle are looked up in the
    same frame (and video); rows without a preceding vehicle get ``NaN``.
    ``prec_lane`` holds the leader's lane label when ``lane`` exists.
    """
    needed = {"preceding_id", "X", "Y", "vx", "vy"}
    missing = needed - set(df.columns)
    if missing:
        raise KeyError(f"Cannot derive preceding gap, missing: {sorted(missing)}")

    df = df.copy()
    src = track_keys(df)[:-1]
    extra = ["lane"] if "lane" in df.columns else []
    leaders = df[[*src, "track_id", "frame", "X", "Y", "vx", "vy", *extra]].rename(
        columns={
            "track_id": "preceding_id",
            "X": "_lead_X", "Y": "_lead_Y",
            "vx": "_lead_vx", "vy": "_lead_vy",
            "lane": "prec_lane",
        }
    )
    df = df.merge(leaders, on=[*src, "preceding_id", "frame"], how="left")
    df["prec_dx"] = df["_lead_X"] - df["X"]
    df["prec_dy"] = df["_lead_Y"] - df["Y"]
    df["prec_dist"] = np.hypot(df["prec_dx"], df["prec_dy"])
    # Relative velocity of the leader as seen from the follower; the TTC
    # closing speed is the projection of this onto the gap vector.
    df["prec_dvx"] = df["_lead_vx"] - df["vx"]
    df["prec_dvy"] = df["_lead_vy"] - df["vy"]
    return df.drop(columns=["_lead_X", "_lead_Y", "_lead_vx", "_lead_vy"])


def add_following_gap(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``foll_dx/dy/dist/dvx/dvy`` using the ``following_id`` column.

    Mirror of :func:`add_preceding_gap` for the vehicle behind.
    """
    needed = {"following_id", "X", "Y", "vx", "vy"}
    missing = needed - set(df.columns)
    if missing:
        raise KeyError(f"Cannot derive following gap, missing: {sorted(missing)}")

    df = df.copy()
    src = track_keys(df)[:-1]
    followers = df[[*src, "track_id", "frame", "X", "Y", "vx", "vy"]].rename(
        columns={
            "track_id": "following_id",
            "X": "_foll_X", "Y": "_foll_Y",
            "vx": "_foll_vx", "vy": "_foll_vy",
        }
    )
    df = df.merge(followers, on=[*src, "following_id", "frame"], how="left")
    df["foll_dx"] = df["_foll_X"] - df["X"]
    df["foll_dy"] = df["_foll_Y"] - df["Y"]
    df["foll_dist"] = np.hypot(df["foll_dx"], df["foll_dy"])
    df["foll_dvx"] = df["_foll_vx"] - df["vx"]
    df["foll_dvy"] = df["_foll_vy"] - df["vy"]
    return df.drop(columns=["_foll_X", "_foll_Y", "_foll_vx", "_foll_vy"])


def ensure_speed_kmh(
    df: pd.DataFrame, config: DeriveConfig = DeriveConfig()
) -> pd.DataFrame:
    """Ensure a ``speed_kmh`` column exists, deriving it when necessary.

    Priority: existing ``speed_kmh`` > ``kf_speed_kmh`` > ``kf_speed``
    (m/s) > ``kf_vx``/``kf_vy`` magnitude > finite differences of the
    raw positions (via :func:`add_kinematics`).
    """
    if "speed_kmh" in df.columns:
        return df
    df = df.copy()
    if "kf_speed_kmh" in df.columns:
        df["speed_kmh"] = df["kf_speed_kmh"]
    elif "kf_speed" in df.columns:
        df["speed_kmh"] = df["kf_speed"] * 3.6
    elif "kf_vx" in df.columns and "kf_vy" in df.columns:
        df["speed_kmh"] = np.hypot(df["kf_vx"], df["kf_vy"]) * 3.6
    else:
        df = add_kinematics(df, config)
    return df


def prepare(
    df: pd.DataFrame, config: DeriveConfig = DeriveConfig()
) -> pd.DataFrame:
    """Make a raw published DRIFT table fully analysis-ready.

    Adds time, metric kinematics, speed, and (when ``preceding_id`` is
    available) the preceding-vehicle gap columns. Already-processed
    exports pass through unchanged apart from column aliasing.
    """
    df = ensure_speed_kmh(df, config)
    if "X" not in df.columns:
        df = add_kinematics(df, config)
    has_gap = {"prec_dist", "prec_dx", "prec_dy", "prec_dvx", "prec_dvy"}
    if not has_gap.issubset(df.columns) and "preceding_id" in df.columns:
        if "vx" not in df.columns:
            if {"kf_vx", "kf_vy"}.issubset(df.columns):
                df = df.assign(vx=df["kf_vx"], vy=df["kf_vy"])
            else:
                df = add_kinematics(df, config)
        df = add_preceding_gap(df)
    return df
