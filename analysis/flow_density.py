"""Macroscopic flow-density (Q-K) analysis.

Vehicle counts and speeds are aggregated per measurement zone and time
interval, following Edie's generalized definitions:

    density = mean vehicles present / (road length x lanes)   [veh/km/lane]
    flow    = density x space-mean speed                      [veh/h/lane]

Zone labels are the leading letter of the ``lane`` column (``'A2'`` is
lane 2 of zone A). Road lengths per zone come from ``roi_lanes.json``;
lane counts default to the number of distinct lanes observed per zone.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Optional

import matplotlib.pyplot as plt
import pandas as pd

from .derive import ensure_speed_kmh
from .io import zone_from_lane


@dataclass
class FlowDensityConfig:
    """Tunable parameters for Q-K aggregation."""

    time_interval_s: int = 5        # aggregation window
    fps: int = 30                   # video frame rate
    max_speed_kmh: float = 150.0    # rows above this are tracking errors
    default_length_km: float = 0.35  # fallback when a zone length is unknown


def compute_flow_density(
    df: pd.DataFrame,
    zone_lengths_km: Optional[Dict[str, float]] = None,
    zone_lane_counts: Optional[Dict[str, int]] = None,
    config: FlowDensityConfig = FlowDensityConfig(),
) -> pd.DataFrame:
    """Aggregate trajectories into per-zone, per-interval flow and density.

    Returns a DataFrame with columns ``time_group, zone,
    avg_vehicles_per_frame, mean_speed, road_length_km, num_lanes,
    density, flow``.
    """
    df = ensure_speed_kmh(df.copy())
    df = df[df["speed_kmh"] < config.max_speed_kmh]
    df["zone"] = df["lane"].map(zone_from_lane)
    df = df[df["zone"] != ""]

    frames_per_interval = config.fps * config.time_interval_s
    df["time_group"] = df["frame"] // frames_per_interval

    if zone_lane_counts is None:
        zone_lane_counts = (
            df[["zone", "lane"]].dropna().drop_duplicates()
            .groupby("zone")["lane"].nunique().to_dict()
        )
    zone_lengths_km = zone_lengths_km or {}

    # Vehicles present per frame, averaged inside each interval — this is
    # the time-mean occupancy that Edie's density definition requires.
    per_frame = (
        df.groupby(["zone", "frame"])["track_id"].nunique().reset_index(name="n")
    )
    per_frame["time_group"] = per_frame["frame"] // frames_per_interval
    occupancy = (
        per_frame.groupby(["time_group", "zone"])["n"].mean()
        .reset_index(name="avg_vehicles_per_frame")
    )
    speed = (
        df.groupby(["time_group", "zone"])["speed_kmh"].mean()
        .reset_index(name="mean_speed")
    )

    result = occupancy.merge(speed, on=["time_group", "zone"])
    result["road_length_km"] = (
        result["zone"].map(zone_lengths_km).fillna(config.default_length_km)
    )
    result["num_lanes"] = result["zone"].map(zone_lane_counts).fillna(1)
    result["density"] = result["avg_vehicles_per_frame"] / (
        result["road_length_km"] * result["num_lanes"]
    )
    result["flow"] = result["density"] * result["mean_speed"]
    return result


def capacity_statistics(result: pd.DataFrame, min_points: int = 5) -> pd.DataFrame:
    """Per-zone capacity (max observed flow) and critical density."""
    rows = []
    for zone, zone_data in result.groupby("zone"):
        if len(zone_data) < min_points:
            continue
        at_capacity = zone_data.loc[zone_data["flow"].idxmax()]
        rows.append(
            {
                "zone": zone,
                "capacity_vph": round(float(at_capacity["flow"]), 1),
                "critical_density_vpk": round(float(at_capacity["density"]), 1),
                "speed_at_capacity_kmh": round(float(at_capacity["mean_speed"]), 1),
                "num_observations": len(zone_data),
            }
        )
    return pd.DataFrame(rows)


def plot_macro_qk(result: pd.DataFrame, output_path: str,
                  label: str = "site", time_interval_s: int = 5) -> None:
    """Site-level macro Q-K diagram in the original ``macro_qk_<site>`` style.

    Zones share the cool "winter" palette, large translucent markers,
    and a dashed grid — the exact look of the legacy site_QK figures.
    """
    zones = sorted(result["zone"].unique())
    if not zones:
        return
    palette = plt.get_cmap("winter")
    zone_colors = {z: palette(i / max(1, len(zones) - 1)) for i, z in enumerate(zones)}

    fig, ax = plt.subplots(figsize=(12, 8))
    for zone in zones:
        zone_data = result[result["zone"] == zone]
        ax.scatter(
            zone_data["density"], zone_data["flow"],
            color=zone_colors[zone], alpha=0.5, label=f"Zone {zone}",
            s=70, edgecolor=zone_colors[zone],
        )
    ax.set_xlabel("Density (vehicle/km/lane)", fontsize=16)
    ax.set_ylabel("Flow (vehicle/h/lane)", fontsize=16)
    ax.legend(loc="upper right", fontsize=14)
    ax.grid(True, alpha=1, linestyle="--")
    ax.set_title(f"Q-K Diagram for Site {label} (Time Interval: {time_interval_s}s)",
                 fontsize=18)
    fig.savefig(output_path, dpi=250, bbox_inches="tight")
    plt.close(fig)


def plot_qk_detailed(result: pd.DataFrame, output_path: str,
                     label: str = "site") -> None:
    """Detailed per-zone Q-K figure, points colored by space-mean speed.

    One subplot per zone with a shared speed colorbar — the format of
    the original ``q-k-plot-<site>`` figures.
    """
    zones = sorted(result["zone"].unique())
    if not zones:
        return
    vmax = float(result["mean_speed"].quantile(0.98))
    fig, axes = plt.subplots(
        1, len(zones), figsize=(5.2 * len(zones), 4.6),
        sharex=True, sharey=True, squeeze=False, layout="constrained",
    )
    scatter = None
    for ax, zone in zip(axes[0], zones):
        zone_data = result[result["zone"] == zone]
        scatter = ax.scatter(
            zone_data["density"], zone_data["flow"],
            c=zone_data["mean_speed"], cmap="RdYlGn", vmin=0, vmax=vmax,
            s=42, alpha=0.85, edgecolors="white", linewidth=0.4,
        )
        ax.set_title(f"Zone {zone} (n={len(zone_data)})")
        ax.set_xlabel("Density (veh/km/lane)")
        ax.set_xlim(left=0)
        ax.set_ylim(bottom=0)
        ax.grid(alpha=0.3, linestyle="--")
    axes[0][0].set_ylabel("Flow (veh/h/lane)")
    colorbar = fig.colorbar(scatter, ax=axes[0], fraction=0.03, pad=0.01)
    colorbar.set_label("Space-mean speed (km/h)")
    fig.suptitle(f"Flow-density by zone — Site {label}")
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def run(
    input_path: str,
    output_dir: str,
    road_lengths_json: Optional[str] = None,
    site_id: Optional[str] = None,
    config: FlowDensityConfig = FlowDensityConfig(),
    label: str = "site",
) -> pd.DataFrame:
    """Load trajectories and write Q-K figures, data CSV, and capacity CSV."""
    from .io import load_road_lengths, load_trajectories

    os.makedirs(output_dir, exist_ok=True)
    df = load_trajectories(
        input_path,
        columns=["track_id", "frame", "lane", "center_x", "center_y",
                 "timestamp", "kf_vx", "kf_vy", "kf_speed", "kf_speed_kmh"],
    )
    zone_lengths = (
        load_road_lengths(road_lengths_json, site_id)
        if road_lengths_json and site_id else None
    )
    result = compute_flow_density(df, zone_lengths, config=config)
    stats = capacity_statistics(result)

    plot_qk_detailed(result, os.path.join(output_dir, f"q-k-plot-{label}.png"),
                     label=label)
    plot_macro_qk(result, os.path.join(output_dir, f"macro_qk_{label}.png"),
                  label=label, time_interval_s=config.time_interval_s)
    result.to_csv(os.path.join(output_dir, f"flow_density_data_{label}.csv"), index=False)
    stats.to_csv(os.path.join(output_dir, f"capacity_stats_{label}.csv"), index=False)
    return stats
