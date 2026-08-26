"""Lane-change detection and follower-impact analysis.

A lane change is any frame at which a vehicle's ``lane`` label differs
from its label in the previous frame. For each event the follower in the
target lane (``following_id``) is looked up and its speed profile around
the event is extracted, quantifying the speed drop the lane change caused.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .derive import ensure_speed_kmh


@dataclass
class LaneChangeConfig:
    """Tunable parameters for the follower-impact window."""

    fps: int = 30                # video frame rate
    window_before_s: float = 3.0  # seconds of follower history before the event
    window_after_s: float = 5.0   # seconds of follower reaction after the event


def detect_lane_changes(df: pd.DataFrame) -> pd.DataFrame:
    """Return one row per lane-change event.

    Columns: ``track_id, frame, old_lane, new_lane, center_x, center_y``.
    """
    df = df.sort_values(["track_id", "frame"])
    prev_lane = df.groupby("track_id")["lane"].shift(1)
    changed = df["lane"].notna() & prev_lane.notna() & (df["lane"] != prev_lane)
    events = df.loc[changed, ["track_id", "frame", "lane"]].copy()
    events = events.rename(columns={"lane": "new_lane"})
    events["old_lane"] = prev_lane[changed].values
    for coord in ("center_x", "center_y"):
        events[coord] = df.loc[changed, coord].values if coord in df.columns else np.nan
    return events.reset_index(drop=True)


def analyze_follower_impact(
    df: pd.DataFrame,
    events: pd.DataFrame,
    config: LaneChangeConfig = LaneChangeConfig(),
) -> List[Dict]:
    """Extract follower speed profiles around each lane-change event.

    Returns one record per event that has a usable follower, containing
    the relative-time grid, the speed profile, and the resulting speed
    drop (mean speed before the event minus minimum speed after it).
    """
    if "following_id" not in df.columns:
        return []
    df = ensure_speed_kmh(df)
    frames_before = int(config.window_before_s * config.fps)
    frames_after = int(config.window_after_s * config.fps)

    # Index follower trajectories once for fast slicing.
    by_track = {tid: g.sort_values("frame") for tid, g in df.groupby("track_id")}
    event_rows = df.set_index(["track_id", "frame"])

    impacts: List[Dict] = []
    for event in events.itertuples(index=False):
        try:
            follower_id = event_rows.loc[(event.track_id, event.frame), "following_id"]
        except KeyError:
            continue
        if isinstance(follower_id, pd.Series):
            follower_id = follower_id.iloc[0]
        if pd.isna(follower_id) or int(follower_id) not in by_track:
            continue

        window = by_track[int(follower_id)]
        window = window[
            (window["frame"] >= event.frame - frames_before)
            & (window["frame"] <= event.frame + frames_after)
        ]
        if len(window) < 5:
            continue

        rel_times = (window["frame"].to_numpy() - event.frame) / config.fps
        speeds = window["speed_kmh"].to_numpy()
        before = speeds[rel_times < 0]
        after = speeds[rel_times > 0]
        speed_before = float(before.mean()) if before.size else float(speeds[0])
        speed_after_min = float(after.min()) if after.size else float(speeds[-1])
        impacts.append(
            {
                "event_id": f"{event.track_id}_{event.frame}",
                "lc_track_id": event.track_id,
                "follower_id": int(follower_id),
                "frame": event.frame,
                "rel_times": rel_times,
                "speeds": speeds,
                "speed_before": speed_before,
                "speed_after_min": speed_after_min,
                "speed_drop": speed_before - speed_after_min,
                "position_x": event.center_x,
                "position_y": event.center_y,
            }
        )
    return impacts


def plot_impact_profiles(
    impacts: List[Dict],
    output_path: str,
    config: LaneChangeConfig = LaneChangeConfig(),
) -> None:
    """Overlay follower speed profiles with their average in red."""
    if not impacts:
        return
    fig, ax = plt.subplots(figsize=(12, 6))
    grid = np.linspace(-config.window_before_s, config.window_after_s, 80)
    interpolated = []
    for item in impacts:
        ax.plot(item["rel_times"], item["speeds"], color="gray", alpha=0.1, lw=0.5)
        interpolated.append(np.interp(grid, item["rel_times"], item["speeds"]))
    ax.plot(grid, np.mean(interpolated, axis=0), color="red", lw=3,
            label="Average follower speed")
    ax.axvline(0, color="black", linestyle="--", lw=2, label="Lane-change event")
    ax.set_xlabel("Time relative to lane change (s)")
    ax.set_ylabel("Speed (km/h)")
    ax.set_title("Impact of lane changes on following-vehicle speed")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_event_density(
    events: pd.DataFrame,
    output_path: str,
    background_path: str | None = None,
    label: str = "site",
    grid_size: int = 96,
) -> None:
    """Spatial density of lane-change events in the DRIFT paper style.

    Event counts per spatial bin are drawn over the aerial reference
    image on a logarithmic magma scale, with a dark "Site X  n=…" stamp.
    """
    from matplotlib.colors import LogNorm

    from .map_plots import IMAGE_EXTENT, map_axis, site_stamp

    data = events.dropna(subset=["center_x", "center_y"])
    if data.empty:
        return
    width, height = IMAGE_EXTENT[1], IMAGE_EXTENT[2]
    counts = np.zeros((grid_size, grid_size))
    x = np.clip((data["center_x"].to_numpy() / width * grid_size).astype(int),
                0, grid_size - 1)
    y = np.clip((data["center_y"].to_numpy() / height * grid_size).astype(int),
                0, grid_size - 1)
    np.add.at(counts, (y, x), 1)

    fig = plt.figure(figsize=(8.6, 5.1), layout="constrained")
    ax = fig.add_subplot(1, 1, 1)
    map_axis(ax, background_path)
    im = ax.imshow(
        np.ma.masked_less(counts, 1),
        extent=IMAGE_EXTENT,
        origin="upper",
        cmap="magma",
        norm=LogNorm(vmin=1, vmax=max(2.0, counts.max())),
        alpha=0.85,
        interpolation="nearest",
    )
    site_stamp(ax, f"Site {label}", f"n={len(data):,}")
    colorbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01)
    colorbar.set_label("Lane-change events per spatial bin")
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_speed_drop_scatter(impacts: List[Dict], output_path: str) -> None:
    """Scatter of follower speed drop against its pre-event speed."""
    if not impacts:
        return
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.scatter(
        [d["speed_before"] for d in impacts],
        [d["speed_drop"] for d in impacts],
        alpha=0.5, s=50,
    )
    ax.set_xlabel("Initial speed (km/h)")
    ax.set_ylabel("Speed drop (km/h)")
    ax.set_title("Speed drop vs. initial speed after a lane change")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def run(
    input_path: str,
    output_dir: str,
    config: LaneChangeConfig = LaneChangeConfig(),
    label: str = "site",
    background_path: str | None = None,
) -> Dict[str, int]:
    """Load trajectories, detect events, and write figures + event CSV."""
    from .io import load_trajectories

    os.makedirs(output_dir, exist_ok=True)
    df = load_trajectories(
        input_path,
        columns=["track_id", "frame", "lane", "center_x", "center_y",
                 "kf_vx", "kf_vy", "kf_speed_kmh", "following_id"],
    )
    events = detect_lane_changes(df)
    impacts = analyze_follower_impact(df, events, config)

    plot_event_density(
        events, os.path.join(output_dir, f"lane_change_density-{label}.png"),
        background_path=background_path, label=label,
    )
    plot_impact_profiles(
        impacts, os.path.join(output_dir, f"lane_change_impact_{label}.png"), config
    )
    plot_speed_drop_scatter(
        impacts, os.path.join(output_dir, f"lane_change_scatter_{label}.png")
    )
    export = pd.DataFrame(
        [{k: d[k] for k in ("event_id", "lc_track_id", "follower_id", "frame",
                            "position_x", "position_y", "speed_before",
                            "speed_after_min", "speed_drop")} for d in impacts]
    ) if impacts else events
    export.to_csv(os.path.join(output_dir, f"lane_change_events_{label}.csv"), index=False)
    return {"num_events": len(events), "num_impacts": len(impacts)}
