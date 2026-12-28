"""Frame-level speeds, interval-weighted site speeds, and the corridor speed profile.

Implements the manuscript's speed procedures (Methods, "Frame-level speed
computation", "Average-speed aggregation", "Corridor-level speed profiling"):

- d_t = s * ||c_t - c_{t-1}||  (vehicle-centre pixels, s m/px), only for
  consecutive frames of one track (frame gaps are dropped);
- v_t = d_t / dt * 3.6 km/h with dt = 1 / fps, where fps is fitted per file
  from the wall-clock ``timestamp`` column (29.97 or 59.94 fps in DRIFT),
  never a hard-coded 30;
- frame-level speeds above 200 km/h are dropped;
- 5-min x site x zone means, file means combined with unique-vehicle weights;
- corridor profile: frame-level speeds projected into a shared metric frame
  and averaged on a square grid.
"""

from __future__ import annotations

import glob
import json
import os
import re
from dataclasses import dataclass, field
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd

from .io import SITE_MPP, V2_COLUMNS, to_reference_frame

NOMINAL_MPP = 350.0 / 3840.0  # ~350 m ground extent over the 3840-px frame width
MAX_SPEED_KMH = 200.0
RAW_COLUMNS = ["track_id", "frame", "center_x", "center_y", "lane", "timestamp"]

# Local equirectangular frame of fig_corridor_v4.py:41-44 (speed_traj_20261006).
LON0, LAT0 = 127.355, 36.363
_MLON, _MLAT = 111320.0 * np.cos(np.radians(LAT0)), 110574.0
LONLAT_TO_M = np.array([[_MLON, 0, -LON0 * _MLON], [0, _MLAT, -LAT0 * _MLAT], [0, 0, 1]])


def clock_seconds(timestamp: pd.Series) -> np.ndarray:
    """``HH:MM:SS.mmm`` wall-clock strings -> seconds since midnight."""
    return pd.to_timedelta(timestamp).dt.total_seconds().to_numpy(dtype=float)


def fit_fps(frame: np.ndarray, seconds: np.ndarray) -> Tuple[float, float]:
    """Least-squares ``seconds = t0 + frame / fps``; returns ``(fps, t0)``."""
    slope, t0 = np.polyfit(np.asarray(frame, float), np.asarray(seconds, float), 1)
    return 1.0 / slope, t0


def zone_of(lane: pd.Series) -> pd.Series:
    """Zone prefix letters of lane codes (``'C4'`` -> ``'C'``); '' when unassigned."""
    return lane.astype("string").str.extract(r"^\s*([A-Za-z]+)", expand=False).str.upper().fillna("")


def frame_speeds(
    df: pd.DataFrame,
    meters_per_pixel: float,
    fps: float,
    max_speed_kmh: float = MAX_SPEED_KMH,
) -> Tuple[pd.DataFrame, Dict[str, int]]:
    """Manuscript frame-level speeds for one video file.

    Returns one row per retained consecutive-frame pair (attributes of frame
    t: ``track_id, frame, clock_s, center_x, center_y, lane, d_m, speed_kmh``)
    and counts of rows/pairs removed by each rule.
    """
    d = df.sort_values(["track_id", "frame"], kind="stable").drop_duplicates(["track_id", "frame"])
    tid = d["track_id"].to_numpy()
    fr = d["frame"].to_numpy()
    x = d["center_x"].to_numpy(dtype=float)
    y = d["center_y"].to_numpy(dtype=float)
    same = tid[1:] == tid[:-1]
    consecutive = same & (np.diff(fr) == 1)
    dist = meters_per_pixel * np.hypot(np.diff(x), np.diff(y))
    speed = dist * fps * 3.6  # dt = 1 / fps for consecutive frames
    keep = consecutive & (speed <= max_speed_kmh)
    out = d.iloc[1:][keep].copy()
    out["d_m"] = dist[keep]
    out["speed_kmh"] = speed[keep]
    counts = {
        "rows": int(len(df)),
        "duplicate_rows": int(len(df) - len(d)),
        "same_track_pairs": int(same.sum()),
        "gap_pairs_dropped": int((same & ~consecutive).sum()),
        "over_max_dropped": int((consecutive & (speed > max_speed_kmh)).sum()),
        "pairs_kept": int(keep.sum()),
    }
    return out, counts


def load_file_speeds(path: str, meters_per_pixel: float) -> Tuple[pd.DataFrame, Dict, pd.Series]:
    """Read one raw DRIFT CSV, fit its fps from timestamps, return frame-level speeds.

    ``clock_s`` of every row is replaced by the fitted frame time ``t0 + frame / fps``
    (removes the 1-ms rounding of the stored timestamps). Also returns the fitted
    clock time of every distinct frame present in the file.
    """
    available = pd.read_csv(path, nrows=0).columns
    df = pd.read_csv(path, usecols=[c for c in RAW_COLUMNS + V2_COLUMNS if c in available],
                     engine="pyarrow")
    df = to_reference_frame(df).drop(columns=[c for c in V2_COLUMNS if c in df.columns])
    per_frame = pd.Series(clock_seconds(df["timestamp"]), index=df["frame"]).groupby(level=0).first()
    df = df.drop(columns="timestamp")
    fps, t0 = fit_fps(per_frame.index.to_numpy(), per_frame.to_numpy())
    fitted = t0 + per_frame.index.to_numpy() / fps
    df["clock_s"] = t0 + df["frame"].to_numpy() / fps
    pairs, counts = frame_speeds(df, meters_per_pixel, fps)
    info = dict(counts, fps=float(fps), t0_clock_s=float(t0),
                fit_max_abs_resid_s=float(np.abs(per_frame.to_numpy() - fitted).max()),
                frames_present=int(len(per_frame)),
                frame_min=int(per_frame.index.min()), frame_max=int(per_frame.index.max()),
                clock_start_s=float(fitted.min()), clock_end_s=float(fitted.max() + 1 / fps),
                tracks=int(df["track_id"].nunique()))
    return pairs, info, pd.Series(fitted, index=per_frame.index)


def file_interval_means(pairs: pd.DataFrame, interval_s: float = 300.0) -> pd.DataFrame:
    """Per (interval, zone) mean frame-level speed and unique-vehicle count of one file."""
    z = zone_of(pairs["lane"])
    sel = z != ""
    g = pd.DataFrame({
        "interval": (pairs["clock_s"].to_numpy() // interval_s).astype(np.int64)[sel.to_numpy()],
        "zone": z[sel].to_numpy(),
        "track_id": pairs["track_id"].to_numpy()[sel.to_numpy()],
        "speed_kmh": pairs["speed_kmh"].to_numpy()[sel.to_numpy()],
    }).groupby(["interval", "zone"])
    return g.agg(mean_kmh=("speed_kmh", "mean"), n_vehicles=("track_id", "nunique"),
                 n_obs=("speed_kmh", "size")).reset_index()


def interval_weighted_speeds(file_means: pd.DataFrame) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Combine file means (columns ``site, file, interval, zone, mean_kmh, n_vehicles``).

    Eq. (weighted_speed_interval): v_{s,t,z} = sum_f N_f v_f / sum_f N_f;
    Eq. (weighted_speed_site):     v_s = sum_j N_j v_j / sum_j N_j, N_j = sum_f N_f.
    """
    fm = file_means.assign(_w=file_means["n_vehicles"] * file_means["mean_kmh"])
    cell = fm.groupby(["site", "interval", "zone"]).agg(
        wsum=("_w", "sum"), n_vehicles=("n_vehicles", "sum"), n_files=("file", "nunique")).reset_index()
    cell["mean_kmh"] = cell["wsum"] / cell["n_vehicles"]
    cell = cell.drop(columns="wsum")
    site = cell.assign(_w=cell["n_vehicles"] * cell["mean_kmh"]).groupby("site").agg(
        wsum=("_w", "sum"), n_weight=("n_vehicles", "sum"), n_interval_zone=("mean_kmh", "size"),
        unweighted_mean_kmh=("mean_kmh", "mean")).reset_index()
    site["weighted_mean_kmh"] = site["wsum"] / site["n_weight"]
    return cell, site.drop(columns="wsum")


# ------------------------------------------------------------------ corridor
def parse_shift_report(path: str) -> Dict[str, Tuple[float, float]]:
    """Per-site translation refinement lines ``  A: shift=(+11.7,+27.8) m`` of corridor_v4_report.txt."""
    pat = re.compile(r"^\s*([A-I]): shift=\(([-+\d.]+),([-+\d.]+)\) m")
    with open(path, encoding="utf-8") as f:
        return {m[1]: (float(m[2]), float(m[3])) for m in map(pat.match, f) if m}


def corridor_matrices(georef_json: str, shifts_m: Dict[str, Tuple[float, float]]) -> Dict[str, np.ndarray]:
    """Site reference-pixel -> corridor metres (Easting, Northing) 3x3 homographies.

    Same composition as fig_corridor_v4.py:45 (``LL2M @ reference_pixel_to_lonlat_3x3``)
    followed by the rotation-free per-site translation of fig_corridor_v4.py:121-125
    (theta = 0 there, so the correction is a pure shift).
    """
    with open(georef_json, encoding="utf-8") as f:
        geo = json.load(f)
    out = {}
    for site, (tx, ty) in shifts_m.items():
        shift = np.array([[1, 0, tx], [0, 1, ty], [0, 0, 1]], float)
        out[site] = shift @ LONLAT_TO_M @ np.array(geo[site]["reference_pixel_to_lonlat_3x3"], float)
    return out


def apply_h(m: np.ndarray, xy: np.ndarray) -> np.ndarray:
    xy = np.asarray(xy, float)
    h = np.c_[xy, np.ones(len(xy))] @ m.T
    return h[:, :2] / h[:, 2:]


@dataclass
class CorridorGrid:
    """Running sum/count of a value on a square metric grid."""

    x0: float
    y0: float
    nx: int
    ny: int
    cell_m: float = 10.0
    sums: np.ndarray = field(init=False)
    counts: np.ndarray = field(init=False)

    def __post_init__(self) -> None:
        self.sums = np.zeros((self.ny, self.nx))
        self.counts = np.zeros((self.ny, self.nx), dtype=np.int64)

    @classmethod
    def covering(cls, points: np.ndarray, cell_m: float = 10.0) -> "CorridorGrid":
        lo = np.floor(points.min(0) / cell_m) * cell_m
        n = np.ceil((points.max(0) - lo) / cell_m).astype(int) + 1
        return cls(float(lo[0]), float(lo[1]), int(n[0]), int(n[1]), cell_m)

    def add(self, en: np.ndarray, values: np.ndarray) -> None:
        ix = np.floor((en[:, 0] - self.x0) / self.cell_m).astype(int)
        iy = np.floor((en[:, 1] - self.y0) / self.cell_m).astype(int)
        ok = (ix >= 0) & (ix < self.nx) & (iy >= 0) & (iy < self.ny)
        np.add.at(self.sums, (iy[ok], ix[ok]), values[ok])
        np.add.at(self.counts, (iy[ok], ix[ok]), 1)

    def mean(self, min_obs: int = 3) -> np.ndarray:
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(self.counts >= min_obs, self.sums / self.counts, np.nan)

    def edges(self) -> Tuple[np.ndarray, np.ndarray]:
        return (self.x0 + self.cell_m * np.arange(self.nx + 1),
                self.y0 + self.cell_m * np.arange(self.ny + 1))


# ------------------------------------------------------------------ pipeline
FIG_W, FIG_H = 3840, 2160  # DRIFT reference-frame size (px)


def apply_style() -> None:
    """Pretendard (if installed), top/right spines off, frameless legends."""
    import matplotlib as mpl
    from matplotlib import font_manager

    for w in ("Regular", "Medium", "SemiBold", "Bold"):
        p = os.path.expanduser(f"~/.fonts/pretendard/Pretendard-{w}.otf")
        if os.path.exists(p):
            font_manager.fontManager.addfont(p)
            mpl.rcParams["font.family"] = "Pretendard"
    mpl.rcParams.update({"axes.spines.top": False, "axes.spines.right": False,
                         "legend.frameon": False, "savefig.dpi": 300, "pdf.fonttype": 42})


def site_files(input_root: str, site: str) -> List[str]:
    files = glob.glob(os.path.join(input_root, site, "drone_*.csv"))
    return sorted(files, key=lambda p: int(re.search(r"drone_(\d+)", p)[1]))


def run(input_root: str, output_dir: str, georef_json: str, shift_report: str, roi_json: str,
        meters_per_pixel: float | None = None, sites: Sequence[str] = tuple("ABCDEFGHI"),
        interval_s: float = 300.0, cell_m: float = 10.0, min_obs: int = 3,
        speed_dir: str | None = None, exclude: Sequence[str] = ()) -> Dict:
    """Site speed table + interval-weighted averages + corridor grid, one pass over all files.

    Speed tables go to ``speed_dir`` (default ``output_dir``); corridor grid and figure to ``output_dir``.
    ``exclude`` lists ``"<site>/<file stem>"`` keys skipped entirely (e.g. files misregistered to the RoI frame).
    """
    speed_dir = speed_dir or output_dir
    for d in (output_dir, speed_dir):
        os.makedirs(d, exist_ok=True)
    mats = corridor_matrices(georef_json, parse_shift_report(shift_report))
    corners = np.vstack([apply_h(mats[s], [[0, 0], [FIG_W, 0], [FIG_W, FIG_H], [0, FIG_H]]) for s in sites])
    grid = CorridorGrid.covering(corners, cell_m)
    speeds, file_rows, means = {}, [], []
    for site in sites:
        parts = []
        for path in site_files(input_root, site):
            name = os.path.basename(path)[:-4]
            if f"{site}/{name}" in exclude:
                continue
            pairs, info, _ = load_file_speeds(path, meters_per_pixel or SITE_MPP[site])
            file_rows.append(dict(info, site=site, file=name))
            parts.append(pairs["speed_kmh"].to_numpy(np.float32))
            means.append(file_interval_means(pairs, interval_s).assign(site=site, file=name))
            grid.add(apply_h(mats[site], pairs[["center_x", "center_y"]].to_numpy()),
                     pairs["speed_kmh"].to_numpy())
        speeds[site] = np.concatenate(parts)
    files = pd.DataFrame(file_rows)
    file_means = pd.concat(means, ignore_index=True)
    cell, site_avg = interval_weighted_speeds(file_means)
    table = site_speed_table(speeds).merge(site_avg, on="site")
    with open(roi_json, encoding="utf-8") as f:
        roi = json.load(f)
    polys = {s: [apply_h(mats[s], np.asarray(p, float)) for z in roi[f"Site {s}"].values() for p in z.values()]
             for s in sites}
    files.to_csv(os.path.join(speed_dir, "per_file_fps_and_filters.csv"), index=False)
    file_means.to_csv(os.path.join(speed_dir, "file_interval_zone_means.csv"), index=False)
    cell.to_csv(os.path.join(speed_dir, "site_interval_zone_weighted_means.csv"), index=False)
    table.to_csv(os.path.join(speed_dir, "site_speed_table.csv"), index=False)
    mean = grid.mean(min_obs)
    xe, ye = grid.edges()
    iy, ix = np.nonzero(np.isfinite(mean))
    pd.DataFrame({"easting_m": xe[ix] + cell_m / 2, "northing_m": ye[iy] + cell_m / 2,
                  "mean_speed_kmh": mean[iy, ix], "n_obs": grid.counts[iy, ix]}).to_csv(
        os.path.join(output_dir, f"corridor_grid_{cell_m:g}m.csv"), index=False)
    plot_corridor(grid, mean, polys, os.path.join(output_dir, "fig_corridor_speed_profile"), min_obs)
    return dict(files=files, table=table, cell=cell, grid=grid, mean=mean, polys=polys)


def site_speed_table(speeds: Dict[str, np.ndarray]) -> pd.DataFrame:
    """Frame-level percentiles per site and pooled (km/h and m/s)."""
    rows = []
    for site, v in list(speeds.items()) + [("all", np.concatenate(list(speeds.values())))]:
        q = np.quantile(v.astype(float), [0.5, 0.9, 0.99, 0.999])
        r = {"site": site, "n_frame_speeds": int(v.size), "frame_mean_kmh": float(v.mean(dtype=float))}
        for name, val in zip(["p50", "p90", "p99", "p99_9"], q):
            r[f"{name}_kmh"] = float(val)
        r["max_kmh"] = float(v.max())
        for k in [c for c in r if c.endswith("_kmh")]:
            r[k.replace("_kmh", "_ms")] = r[k] / 3.6
        rows.append(r)
    return pd.DataFrame(rows)


def plot_corridor(grid: CorridorGrid, mean: np.ndarray, polys: Dict[str, List[np.ndarray]],
                  output_base: str, min_obs: int, vmax: float = 70.0) -> None:
    """10-m grid of mean frame-level speed, grey projected lane/RoI outlines, site labels."""
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    allp = np.vstack([p for ps in polys.values() for p in ps])
    fig, ax = plt.subplots(figsize=(7.0, 3.8), layout="constrained")  # ~final print width
    for ps in polys.values():
        for p in ps:
            ax.plot(*np.vstack([p, p[:1]]).T, color="#7F7F7F", lw=0.3, alpha=0.8, zorder=3)
    xe, ye = grid.edges()
    im = ax.pcolormesh(xe, ye, np.ma.masked_invalid(mean), cmap="RdYlBu", vmin=0, vmax=vmax,
                       shading="flat", zorder=2, rasterized=True)
    # alternate labels above/below the corridor so overlapping sites (H/I) stay readable
    for k, (s, ps) in enumerate(polys.items()):
        c = np.vstack(ps).mean(0)
        ax.annotate(f"Site {s}", c, xytext=(c[0], c[1] + (130 if k % 2 == 0 else -150)),
                    ha="center", va="center", fontsize=7, fontweight="semibold", zorder=4,
                    bbox=dict(boxstyle="round,pad=0.2", facecolor="white", edgecolor="none", alpha=0.85),
                    arrowprops=dict(arrowstyle="-", color="#555555", lw=0.6, shrinkA=2, shrinkB=0))
    ax.set_aspect("equal")
    pad = 40
    ax.set_xlim(allp[:, 0].min() - pad, allp[:, 0].max() + pad)
    ax.set_ylim(allp[:, 1].min() - 4 * pad, allp[:, 1].max() + 4 * pad)
    ax.set_xlabel("Easting (m)")
    ax.set_ylabel("Northing (m)")
    ax.set_title("Corridor-level mean frame-level speed, Sites A–I", loc="left")
    cb = fig.colorbar(im, ax=ax, fraction=0.025, pad=0.01, extend="max")
    cb.set_label("Mean speed (km/h)")
    ax.legend(handles=[Line2D([0], [0], color="#9A9A9A", lw=1, label="Lane/RoI polygon outline (projected)")],
              loc="upper left", fontsize=6.5,
              title=f"{grid.cell_m:g} m × {grid.cell_m:g} m cells; cells with < {min_obs} observations hidden",
              title_fontsize=6.5)
    fig.savefig(output_base + ".png", dpi=300)
    fig.savefig(output_base + ".pdf")
    plt.close(fig)
