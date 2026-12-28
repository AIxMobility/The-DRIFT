"""Flow-density (Q-K) per lane RoI with Edie's generalized definitions.

For each lane RoI (zone prefix of the ``lane`` code, e.g. ``'E'`` for E1-E3)
and each wall-clock interval (default 5 min):

    TTS = sum over retained frame-level pairs in the RoI of dt = 1 / fps   [veh h]
    TDT = sum over the same pairs of d_t (frame displacement)              [veh km]
    T   = observed time in the interval = distinct video frames / fps      [h]
    L   = summed lane length of the RoI's lane polygons                    [lane km]

    density k = TTS / (T L)   [veh/km/lane]
    flow    q = TDT / (T L)   [veh/h/lane]
    speed   v = TDT / TTS = q / k  [km/h]

Frame-level pairs are the manuscript's (``corridor_speed.frame_speeds``):
consecutive frames only, fps fitted from timestamps, > 200 km/h dropped.
"""

from __future__ import annotations

import glob
import os
from typing import Dict, List

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .corridor_speed import load_file_speeds, zone_of
from .io import SITE_MPP


def lane_length_px(poly: np.ndarray) -> float:
    """Centreline length of an elongated lane polygon.

    Exact for an L x W rectangle and for constant-width curved strips:
    perimeter P = 2(L + W) and area A = L W give L = P/4 + sqrt((P/4)^2 - A).
    """
    p = np.asarray(poly, float)
    q = np.roll(p, -1, axis=0)
    area = 0.5 * abs(np.sum(p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]))
    quarter = np.hypot(*(q - p).T).sum() / 4.0
    return float(quarter + np.sqrt(max(quarter ** 2 - area, 0.0)))


def roi_lane_km(roi_site: Dict, meters_per_pixel: float) -> pd.DataFrame:
    """Per RoI zone: number of lane polygons and summed lane length (km).

    The intersection box (``crossroad*`` key) is not a lane RoI and is skipped.
    """
    rows = [
        {"zone": zone.upper(), "lane": lane, "length_m": lane_length_px(poly) * meters_per_pixel}
        for zone, lanes in roi_site.items() if not zone.lower().startswith("cross")
        for lane, poly in lanes.items()
    ]
    lanes = pd.DataFrame(rows)
    return lanes.groupby("zone").agg(n_lanes=("lane", "size"), lane_km=("length_m", "sum"),
                                     mean_lane_length_m=("length_m", "mean")).assign(
        lane_km=lambda d: d["lane_km"] / 1000.0).reset_index()


def file_totals(pairs: pd.DataFrame, fps: float, interval_s: float) -> pd.DataFrame:
    """Per (interval, zone) TTS (veh h) and TDT (veh km) of one file's frame-level pairs."""
    z = zone_of(pairs["lane"])
    d = pd.DataFrame({
        "interval": (pairs["clock_s"].to_numpy() // interval_s).astype(np.int64),
        "zone": z.to_numpy(), "tdt_km": pairs["d_m"].to_numpy() / 1000.0,
        "track_id": pairs["track_id"].to_numpy(),
    })
    d = d[d["zone"] != ""]
    g = d.groupby(["interval", "zone"])
    out = g.agg(n_pairs=("tdt_km", "size"), tdt_km=("tdt_km", "sum"),
                n_vehicles=("track_id", "nunique")).reset_index()
    out["tts_h"] = out["n_pairs"] / fps / 3600.0
    return out


def file_coverage(frame_clock_s: np.ndarray, fps: float, interval_s: float) -> pd.Series:
    """Observed hours per interval: distinct frames in the interval / fps."""
    iv = (np.asarray(frame_clock_s) // interval_s).astype(np.int64)
    return pd.Series(iv).value_counts().sort_index() / fps / 3600.0


def flow_density(
    totals: pd.DataFrame,
    coverage_h: pd.Series,
    lanes: pd.DataFrame,
    interval_s: float,
    min_coverage_frac: float = 0.5,
) -> pd.DataFrame:
    """Combine per-file totals (summed over files) into k, q, v per (interval, zone)."""
    t = totals.groupby(["interval", "zone"])[["n_pairs", "tdt_km", "tts_h", "n_vehicles"]].sum().reset_index()
    t["observed_h"] = t["interval"].map(coverage_h)
    t = t.merge(lanes[["zone", "n_lanes", "lane_km"]], on="zone", how="inner")
    t = t[t["observed_h"] >= min_coverage_frac * interval_s / 3600.0].copy()
    t["density_veh_km_lane"] = t["tts_h"] / (t["observed_h"] * t["lane_km"])
    t["flow_veh_h_lane"] = t["tdt_km"] / (t["observed_h"] * t["lane_km"])
    t["space_mean_speed_kmh"] = t["tdt_km"] / t["tts_h"]
    t["interval_start"] = pd.to_timedelta(t["interval"] * interval_s, unit="s")
    return t.sort_values(["zone", "interval"]).reset_index(drop=True)


def compute_site(files: List[str], roi_site: Dict, meters_per_pixel: float,
                 interval_s: float = 300.0, min_coverage_frac: float = 0.5):
    """Run the whole Q-K computation over one site's CSV files."""
    totals, cover = [], []
    for path in files:
        pairs, info, frame_clock = load_file_speeds(path, meters_per_pixel)
        totals.append(file_totals(pairs, info["fps"], interval_s))
        cover.append(file_coverage(frame_clock.to_numpy(), info["fps"], interval_s))
    coverage_h = pd.concat(cover).groupby(level=0).sum()
    lanes = roi_lane_km(roi_site, meters_per_pixel)
    return flow_density(pd.concat(totals), coverage_h, lanes, interval_s, min_coverage_frac), lanes, coverage_h


def plot_flow_density(result: pd.DataFrame, output_base: str, title: str,
                      interval_s: float, colors: Dict[str, str] | None = None) -> None:
    """Q-K scatter, one colour + legend entry per lane RoI; saves PNG (300 dpi) and PDF."""
    zones = sorted(result["zone"].unique())
    cmap = plt.get_cmap("tab20")
    colors = colors or {z: cmap(i % 20) for i, z in enumerate(zones)}
    fig, ax = plt.subplots(figsize=(4.8, 3.0), layout="constrained")  # ~final print width
    for z in zones:
        d = result[result["zone"] == z]
        ax.scatter(d["density_veh_km_lane"], d["flow_veh_h_lane"], s=14, color=colors[z],
                   edgecolors="white", linewidths=0.4, label=f"RoI {z} ({int(d['n_lanes'].iloc[0])} lanes, n={len(d)})")
    ax.set_xlabel("Density (veh/km/lane)")
    ax.set_ylabel("Flow (veh/h/lane)")
    ax.set_xlim(left=0)
    ax.set_ylim(bottom=0)
    ax.set_title(title, fontsize=8)
    ax.legend(frameon=False, fontsize=6, ncol=1, loc="upper left", bbox_to_anchor=(1.0, 1.0),
              title=f"Lane RoI ({int(interval_s // 60)}-min intervals)", title_fontsize=6.5)
    fig.savefig(output_base + ".png", dpi=300)
    fig.savefig(output_base + ".pdf")
    plt.close(fig)


def run(input_dir: str, output_dir: str, roi_json: str, site_id: str,
        meters_per_pixel: float | None = None, interval_s: float = 300.0,
        label: str | None = None) -> pd.DataFrame:
    """CLI entry: Q-K per lane RoI of one site; writes CSV, PNG and PDF.

    ``meters_per_pixel`` defaults to the site scale."""
    import json

    meters_per_pixel = meters_per_pixel or SITE_MPP[site_id]
    os.makedirs(output_dir, exist_ok=True)
    with open(roi_json, encoding="utf-8") as f:
        roi_site = json.load(f)[f"Site {site_id}"]
    files = sorted(glob.glob(os.path.join(input_dir, "*.csv")))
    result, lanes, _ = compute_site(files, roi_site, meters_per_pixel, interval_s)
    label = label or site_id
    result.to_csv(os.path.join(output_dir, f"flow_density_{label}.csv"), index=False)
    lanes.to_csv(os.path.join(output_dir, f"roi_lane_lengths_{label}.csv"), index=False)
    plot_flow_density(result, os.path.join(output_dir, f"fig_flow_density_{label}"),
                      f"Flow-density by lane RoI, Site {site_id}", interval_s)
    return result
