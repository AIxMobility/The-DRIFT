"""Per-lane time-space diagrams coloured by frame-level speed.

Position is the projection of the vehicle centre (m, ``meters_per_pixel``)
onto the principal axis of the lane's RoI polygon, oriented in the travel
direction and measured from the upstream end of the polygon. Time is the
fitted wall-clock frame time (``corridor_speed.load_file_speeds``), so 29.97
and 59.94 fps files share one time axis. Colour is the manuscript
frame-level speed (consecutive frames, > 200 km/h dropped).
"""

from __future__ import annotations

import json
import os
from typing import Dict, List, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection

from .corridor_speed import load_file_speeds
from .io import SITE_MPP


def lane_axis(poly_px: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Centroid and unit principal axis of a lane polygon (pixels)."""
    p = np.asarray(poly_px, float)
    c = p.mean(0)
    _, vecs = np.linalg.eigh(np.cov((p - c).T))
    return c, vecs[:, -1]


def lane_time_space(pairs: pd.DataFrame, poly_px: np.ndarray, meters_per_pixel: float) -> pd.DataFrame:
    """Station (m) from the upstream polygon end along the travel direction.

    ``pairs`` holds frame-level rows of one lane with ``source, track_id, frame,
    clock_s, center_x, center_y, speed_kmh``.
    """
    c, axis = lane_axis(poly_px)
    s = (pairs[["center_x", "center_y"]].to_numpy(float) - c) @ axis
    d = pairs.assign(_s=s).sort_values(["source", "track_id", "frame"])
    # travel direction = sign of the median per-track net displacement
    net = d.groupby(["source", "track_id"])["_s"].agg(lambda v: v.iloc[-1] - v.iloc[0])
    sign = 1.0 if np.median(net) >= 0 else -1.0
    poly_s = sign * ((np.asarray(poly_px, float) - c) @ axis)
    return d.assign(station_m=(sign * d["_s"] - poly_s.min()) * meters_per_pixel).drop(columns="_s")


def segments(d: pd.DataFrame, t0: float) -> Tuple[np.ndarray, np.ndarray]:
    """Line segments (time, station) between consecutive frames of a track."""
    t = d["clock_s"].to_numpy() - t0
    s = d["station_m"].to_numpy()
    same = ((d["source"].to_numpy()[1:] == d["source"].to_numpy()[:-1])
            & (d["track_id"].to_numpy()[1:] == d["track_id"].to_numpy()[:-1])
            & (np.diff(d["frame"].to_numpy()) == 1))
    seg = np.stack([np.c_[t[:-1], s[:-1]], np.c_[t[1:], s[1:]]], axis=1)[same]
    return seg, d["speed_kmh"].to_numpy()[1:][same]


def load_lanes(files: Sequence[str], lanes: Sequence[str], meters_per_pixel: float) -> Tuple[pd.DataFrame, List[Dict]]:
    """Frame-level speeds of the requested lane codes from several files."""
    want = {lane.upper() for lane in lanes}
    parts, infos = [], []
    for path in files:
        pairs, info, _ = load_file_speeds(path, meters_per_pixel)
        lane = pairs["lane"].astype("string").str.upper()
        parts.append(pairs[lane.isin(want)].assign(lane=lane, source=os.path.basename(path)))
        infos.append(dict(info, file=path))
    return pd.concat(parts, ignore_index=True), infos


def plot_panels(panels: List[Tuple[str, pd.DataFrame]], t0: float, output_base: str,
                suptitle: str, vmax: float = 70.0, ncols: int = 2) -> None:
    """Grid of time-space panels with a shared 'Speed (km/h)' colour bar; PNG 300 dpi + PDF."""
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(7.0, 1.8 * nrows + 0.8), sharex=True,  # ~final print width
                             squeeze=False, layout="constrained")
    norm = plt.Normalize(0, vmax)
    lc = None
    # column-major so (a)-(c) fill the left column, matching the caption
    for k, (title, d) in enumerate(panels):
        ax = axes[k % nrows][k // nrows]
        seg, val = segments(d, t0)
        lc = LineCollection(seg, cmap="RdYlBu", norm=norm, linewidths=0.4, rasterized=True)  # ~10^5 segments: vector PDF > 10 MB
        lc.set_array(val)
        ax.add_collection(lc)
        ax.autoscale()
        ax.set_ylim(bottom=0)
        ax.set_title(f"({chr(97 + k)}) {title}", loc="left", fontsize=8)
        ax.set_ylabel("Position along lane (m)")
    for ax in axes[-1]:
        ax.set_xlabel("Elapsed time (s)")
    cb = fig.colorbar(lc, ax=axes, orientation="horizontal", fraction=0.04, pad=0.02, extend="max", aspect=50)
    cb.set_label("Speed (km/h)")
    fig.suptitle(suptitle, fontsize=9)
    fig.savefig(output_base + ".png", dpi=300)
    fig.savefig(output_base + ".pdf")
    plt.close(fig)


def run(files: Sequence[str], output_dir: str, roi_json: str, site_id: str,
        lanes: Sequence[str], meters_per_pixel: float | None = None,
        label: str = "site") -> pd.DataFrame:
    """CLI entry: per-lane time-space panels for ``lanes`` (e.g. A4 A5 A6 B1 B2 B3).

    ``meters_per_pixel`` defaults to the site scale."""
    meters_per_pixel = meters_per_pixel or SITE_MPP[site_id]
    os.makedirs(output_dir, exist_ok=True)
    with open(roi_json, encoding="utf-8") as f:
        roi = json.load(f)[f"Site {site_id}"]
    data, _ = load_lanes(files, lanes, meters_per_pixel)
    t0 = float(data["clock_s"].min())
    panels, rows = [], []
    for lane in lanes:
        m = lane.upper()
        poly = roi[m.rstrip("0123456789")][m[len(m.rstrip("0123456789")):]]
        d = lane_time_space(data[data["lane"] == m], np.asarray(poly), meters_per_pixel)
        panels.append((f"Lane {m}", d))
        rows.append(d)
    plot_panels(panels, t0, os.path.join(output_dir, f"fig_time_space_{label}"),
                f"Time-space diagrams, Site {site_id}")
    out = pd.concat(rows, ignore_index=True)
    out.to_csv(os.path.join(output_dir, f"time_space_{label}.csv"), index=False)
    return out
