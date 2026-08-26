"""Derive analysis-ready columns from the raw published DRIFT schema.

The DRIFT dataset on Hugging Face (``Hj-Lee/The-DRIFT``) ships raw
per-frame detections::

    track_id, frame, center_x, center_y, ..., lane,
    preceding_id, following_id, timestamp

The analyses additionally need metric positions, velocities, speeds, and
the gap to the preceding vehicle. This module derives all of them:

- ``time_s``      seconds, parsed from the ``HH:MM:SS.mmm`` timestamp
                  (falls back to ``frame / fps``)
- ``X``, ``Y``    metric positions (``center_x/y`` x meters-per-pixel)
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


@dataclass
class DeriveConfig:
    """Parameters for deriving kinematics from raw detections."""

    meters_per_pixel: float = 0.09  # ~350 m road span over 3840 px
    fps: int = 30                   # frame rate, used when timestamps are absent
    smooth_window: int = 15         # centered rolling-mean window (frames)


def parse_time_seconds(df: pd.DataFrame, fps: int = 30) -> pd.Series:
    """Return a numeric time column in seconds.

    Priority: existing numeric ``time_s``/``timestamp`` > ``HH:MM:SS.mmm``
    timestamp strings > ``frame / fps``.
    """
    if "time_s" in df.columns:
        return df["time_s"]
    if "timestamp" in df.columns:
        ts = df["timestamp"]
        if pd.api.types.is_numeric_dtype(ts):
            return ts - ts.min()
        parsed = pd.to_timedelta(ts, errors="coerce")
        if parsed.notna().any():
            seconds = parsed.dt.total_seconds()
            return seconds - seconds.min()
    return df["frame"] / fps


def add_kinematics(
    df: pd.DataFrame, config: DeriveConfig = DeriveConfig()
) -> pd.DataFrame:
    """Add ``X, Y, vx, vy, speed_kmh`` derived from pixel positions.

    Velocities are centered finite differences of the metric positions
    over ``time_s``, smoothed per track with a rolling mean to suppress
    detection jitter. Columns that already exist are left untouched.
    """
    df = df.copy()
    if "time_s" not in df.columns:
        df["time_s"] = parse_time_seconds(df, config.fps)
    if "X" not in df.columns or "Y" not in df.columns:
        df["X"] = df["center_x"] * config.meters_per_pixel
        df["Y"] = df["center_y"] * config.meters_per_pixel

    if "vx" not in df.columns or "vy" not in df.columns:
        df = df.sort_values(["track_id", "frame"]).reset_index(drop=True)
        vx = np.full(len(df), np.nan)
        vy = np.full(len(df), np.nan)
        for _, idx in df.groupby("track_id").indices.items():
            if len(idx) < 3:
                continue
            t = df["time_s"].to_numpy()[idx]
            if np.any(np.diff(t) <= 0):
                t = idx / float(config.fps)  # fall back to frame time
            vx[idx] = np.gradient(df["X"].to_numpy()[idx], t)
            vy[idx] = np.gradient(df["Y"].to_numpy()[idx], t)
        df["vx"] = vx
        df["vy"] = vy
        window = max(1, config.smooth_window)
        smoothed = (
            df.groupby("track_id")[["vx", "vy"]]
            .transform(lambda s: s.rolling(window, center=True, min_periods=1).mean())
        )
        df[["vx", "vy"]] = smoothed

    if "speed_kmh" not in df.columns:
        df["speed_kmh"] = np.hypot(df["vx"], df["vy"]) * 3.6
    return df


def add_preceding_gap(df: pd.DataFrame) -> pd.DataFrame:
    """Add ``prec_dx/dy/dist/dvx/dvy`` using the ``preceding_id`` column.

    Positions and velocities of the preceding vehicle are looked up in the
    same frame; rows without a preceding vehicle get ``NaN``.
    """
    needed = {"preceding_id", "X", "Y", "vx", "vy"}
    missing = needed - set(df.columns)
    if missing:
        raise KeyError(f"Cannot derive preceding gap, missing: {sorted(missing)}")

    df = df.copy()
    leaders = df[["track_id", "frame", "X", "Y", "vx", "vy"]].rename(
        columns={
            "track_id": "preceding_id",
            "X": "_lead_X", "Y": "_lead_Y",
            "vx": "_lead_vx", "vy": "_lead_vy",
        }
    )
    df = df.merge(leaders, on=["preceding_id", "frame"], how="left")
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
    followers = df[["track_id", "frame", "X", "Y", "vx", "vy"]].rename(
        columns={
            "track_id": "following_id",
            "X": "_foll_X", "Y": "_foll_Y",
            "vx": "_foll_vx", "vy": "_foll_vy",
        }
    )
    df = df.merge(followers, on=["following_id", "frame"], how="left")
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
