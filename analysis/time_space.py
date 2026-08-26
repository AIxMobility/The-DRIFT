"""Time-space diagram construction.

Trajectories are projected onto the road's main axis (the first principal
component of all positions), giving a 1-D station coordinate. Plotting
station against time with points colored by speed yields the classic
time-space diagram in which congestion waves appear as dark bands.

Tracks are split by travel direction (increasing vs. decreasing station)
so opposing flows can be drawn separately.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .derive import DeriveConfig, ensure_speed_kmh, parse_time_seconds


@dataclass
class TimeSpaceConfig:
    """Tunable parameters for track filtering and subsampling."""

    fps: int = 30            # used when no timestamp column exists
    min_track_frames: int = 30  # discard fragments shorter than this
    min_span_m: float = 10.0    # discard tracks that barely move
    subsample_step: int = 3     # keep every n-th point per track


@dataclass
class DirectionalTimeSpace:
    """Point cloud for one travel direction."""

    label: str
    time_s: np.ndarray
    station_m: np.ndarray
    speed_kmh: np.ndarray
    track_count: int


def compute_time_space(
    df: pd.DataFrame,
    config: TimeSpaceConfig = TimeSpaceConfig(),
    x_col: str = "center_x",
    y_col: str = "center_y",
    meters_per_unit: float = 1.0,
) -> Tuple[DirectionalTimeSpace, DirectionalTimeSpace]:
    """Project trajectories to station-time space, split by direction.

    Args:
        df: Trajectory DataFrame with track_id, frame, positions, speed.
        config: Filtering and subsampling parameters.
        x_col / y_col: Position columns. Use metric columns (``X``/``Y``)
            when available; image coordinates work too, but then pass
            ``meters_per_unit`` to convert the station axis to meters.
        meters_per_unit: Scale from position units to meters.

    Returns:
        ``(increasing, decreasing)`` directional point clouds.
    """
    df = ensure_speed_kmh(df, DeriveConfig(fps=config.fps))
    df = df.assign(time_s=parse_time_seconds(df, config.fps))
    df = df.dropna(subset=[x_col, y_col, "speed_kmh", "time_s"])
    df = df.sort_values(["track_id", "frame"])
    time_s = df["time_s"].to_numpy(dtype=float)

    coords = df[[x_col, y_col]].to_numpy(dtype=float) * meters_per_unit
    centered = coords - coords.mean(axis=0)
    # Main road axis = leading eigenvector of the position covariance.
    _, eigenvectors = np.linalg.eigh(np.cov(centered, rowvar=False))
    axis = eigenvectors[:, -1]
    axis = axis if axis[0] >= 0 else -axis
    station = centered @ axis

    track_id = df["track_id"].to_numpy()
    speed = df["speed_kmh"].to_numpy(dtype=float)

    starts = np.flatnonzero(np.concatenate(([True], track_id[1:] != track_id[:-1])))
    ends = np.concatenate((starts[1:], [track_id.size]))

    def collect(positive: bool, label: str) -> DirectionalTimeSpace:
        t_parts, s_parts, v_parts = [], [], []
        count = 0
        for start, end in zip(starts, ends):
            if end - start < config.min_track_frames:
                continue
            span = station[end - 1] - station[start]
            if abs(span) < config.min_span_m or (span > 0) != positive:
                continue
            sel = slice(start, end, config.subsample_step)
            t_parts.append(time_s[sel])
            s_parts.append(station[sel])
            v_parts.append(speed[sel])
            count += 1
        empty = np.asarray([], dtype=float)
        return DirectionalTimeSpace(
            label=label,
            time_s=np.concatenate(t_parts) if t_parts else empty,
            station_m=np.concatenate(s_parts) if s_parts else empty,
            speed_kmh=np.concatenate(v_parts) if v_parts else empty,
            track_count=count,
        )

    return (
        collect(True, "Increasing station (+s)"),
        collect(False, "Decreasing station (−s)"),
    )


def plot_time_space(
    increasing: DirectionalTimeSpace,
    decreasing: DirectionalTimeSpace,
    output_path: str,
    title: str = "Time-space diagram",
    max_speed_kmh: Optional[float] = None,
) -> None:
    """Draw both directions side by side, colored by speed."""
    directions = [d for d in (increasing, decreasing) if d.time_s.size]
    if not directions:
        return
    if max_speed_kmh is None:
        max_speed_kmh = float(np.percentile(
            np.concatenate([d.speed_kmh for d in directions]), 95
        ))
    fig, axes = plt.subplots(
        1, len(directions), figsize=(9 * len(directions), 6),
        sharey=True, squeeze=False,
    )
    scatter = None
    for ax, direction in zip(axes[0], directions):
        scatter = ax.scatter(
            direction.time_s, direction.station_m, c=direction.speed_kmh,
            cmap="RdYlGn", vmin=0, vmax=max_speed_kmh, s=1, rasterized=True,
        )
        ax.set_title(f"{direction.label} ({direction.track_count} tracks)")
        ax.set_xlabel("Time (s)")
        ax.grid(alpha=0.2)
    axes[0][0].set_ylabel("Station (m)")
    fig.colorbar(scatter, ax=axes[0], label="Speed (km/h)", fraction=0.03, pad=0.02)
    fig.suptitle(title)
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def run(
    input_path: str,
    output_dir: str,
    config: TimeSpaceConfig = TimeSpaceConfig(),
    x_col: str = "X",
    y_col: str = "Y",
    meters_per_unit: float = 1.0,
    meters_per_pixel: float = 0.09,
    label: str = "site",
    lane: Optional[str] = None,
) -> Tuple[int, int]:
    """Load trajectories and write the time-space diagram.

    Metric ``X``/``Y`` columns are used when present and derived from
    ``center_x/y`` (via ``meters_per_pixel``) otherwise, so both the raw
    Hugging Face release and processed exports work. Pass ``lane`` (e.g.
    ``"A6"``) to restrict the diagram to one lane — the per-video,
    per-lane figures of the original pipeline. Returns the number of
    tracks drawn per direction.
    """
    from .derive import add_kinematics
    from .io import load_trajectories

    os.makedirs(output_dir, exist_ok=True)
    df = load_trajectories(
        input_path,
        columns=["track_id", "frame", "timestamp", "center_x", "center_y",
                 "lane", x_col, y_col, "kf_vx", "kf_vy", "kf_speed_kmh"],
    )
    if lane is not None:
        if "lane" not in df.columns:
            raise KeyError("Input has no 'lane' column; cannot filter by lane")
        df = df[df["lane"].astype(str).str.upper() == lane.upper()]
        label = f"{label}_{lane}"
    if x_col not in df.columns or y_col not in df.columns:
        df = add_kinematics(
            df, DeriveConfig(meters_per_pixel=meters_per_pixel, fps=config.fps)
        )
    increasing, decreasing = compute_time_space(
        df, config, x_col=x_col, y_col=y_col, meters_per_unit=meters_per_unit
    )
    plot_time_space(
        increasing, decreasing,
        os.path.join(output_dir, f"time_space_{label}.png"),
        title=f"Time-space diagram — {label}",
    )
    return increasing.track_count, decreasing.track_count
