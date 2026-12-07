"""Time-to-Collision (TTC) analysis.

TTC is the time until two vehicles would collide if both kept their
current velocity. It is computed for each follower ``i`` against its
preceding vehicle ``j`` (``preceding_id``) as
``TTC = -|r|^2 / (r . dv)`` with ``r = p_j - p_i`` and ``dv = v_j - v_i``,
for approaching pairs (``r . dv < 0``) only (manuscript Eq. ttc_vector).

:func:`filter_ttc` applies the manuscript filters in order: track-edge
(0.5 s of either track), neighbour-link edge (five 29.97 fps frames of
each contiguous ``preceding_id`` run), distance > 2 m, 0 < TTC <= 10 s,
and a per-site Tukey 1.5-IQR fence.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ["prec_dist", "prec_dx", "prec_dy", "prec_dvx", "prec_dvy"]


@dataclass
class TTCConfig:
    """Tunable parameters for TTC computation and visualization."""

    min_distance_m: float = 2.0   # pairs at <= 2 m are tracking noise
    max_ttc_s: float = 10.0       # larger values carry no risk signal
    track_edge_s: float = 0.5     # dropped at both ends of either vehicle's track
    link_edge_s: float = 5 / 29.97  # five frames at 29.97 fps, per preceding_id run
    tukey_k: float = 1.5          # per-site IQR fence
    grid_size: int = 100          # heatmap resolution (cells per axis)
    min_cell_obs: int = 3         # cells with fewer observations are hidden
    image_resolution: Tuple[int, int] = (3840, 2160)  # source video (px)


# Time comparisons tolerate fitted-clock error (<< one 16.7 ms frame).
_TIME_EPS = 1e-3


def compute_ttc(df: pd.DataFrame, config: TTCConfig = TTCConfig()) -> pd.DataFrame:
    """Add ``closing_speed``, ``ttc_raw`` and ``ttc`` columns.

    ``ttc_raw`` is Definition A for approaching pairs (``NaN`` otherwise);
    ``ttc`` additionally requires distance > ``min_distance_m`` and
    ``0 < TTC <= max_ttc_s``. Temporal-boundary and Tukey filters are in
    :func:`filter_ttc`.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise KeyError(f"Missing columns required for TTC: {missing}")

    df = df.copy()
    dist = df["prec_dist"].to_numpy(dtype=float)
    r_dot_dv = (
        df["prec_dvx"].to_numpy(dtype=float) * df["prec_dx"].to_numpy(dtype=float)
        + df["prec_dvy"].to_numpy(dtype=float) * df["prec_dy"].to_numpy(dtype=float)
    )
    with np.errstate(divide="ignore", invalid="ignore"):
        # Projection of relative velocity onto the gap direction;
        # positive means the follower is closing in.
        df["closing_speed"] = -r_dot_dv / np.where(dist > 1e-3, dist, np.nan)
        ttc_raw = np.where(r_dot_dv < 0, -(dist ** 2) / r_dot_dv, np.nan)
    df["ttc_raw"] = ttc_raw
    keep = (dist > config.min_distance_m) & (ttc_raw > 0) & (ttc_raw <= config.max_ttc_s)
    df["ttc"] = np.where(keep, ttc_raw, np.nan)
    return df


def tukey_bounds(values: np.ndarray, k: float = 1.5) -> Tuple[float, float]:
    """Return the Tukey fence ``[Q1 - k IQR, Q3 + k IQR]``."""
    q1, q3 = np.percentile(values, [25, 75])
    return float(q1 - k * (q3 - q1)), float(q3 + k * (q3 - q1))


def boundary_masks(df: pd.DataFrame, config: TTCConfig = TTCConfig()) -> Tuple[pd.Series, pd.Series]:
    """Masks (True = keep) for the track-edge and neighbour-link-edge filters.

    Needs ``time_s``, ``frame``, ``track_id``, ``preceding_id`` (and
    ``source`` when several videos are concatenated).
    """
    from .derive import track_keys

    keys = track_keys(df)
    src = keys[:-1]
    t = df["time_s"]
    bounds = df.groupby(keys)["time_s"].agg(["min", "max"])
    own = df[keys].merge(bounds, left_on=keys, right_index=True, how="left")
    lead_bounds = bounds.rename_axis(index={"track_id": "preceding_id"})
    lead = df[[*src, "preceding_id"]].merge(
        lead_bounds, left_on=[*src, "preceding_id"], right_index=True, how="left"
    )
    edge = config.track_edge_s - _TIME_EPS
    track_ok = (
        (t - own["min"].to_numpy() >= edge) & (own["max"].to_numpy() - t >= edge)
        & (t - lead["min"].to_numpy() >= edge) & (lead["max"].to_numpy() - t >= edge)
    )

    # Contiguous runs of one preceding_id along each follower track.
    order = df.sort_values([*keys, "frame"]).index
    s = df.loc[order]
    pid = s["preceding_id"].fillna(-1)
    new_track = (s[keys] != s[keys].shift()).any(axis=1)
    run = (new_track | (pid != pid.shift())).cumsum()
    rs = s.groupby(run)["time_s"].transform("min")
    re = s.groupby(run)["time_s"].transform("max")
    link_edge = config.link_edge_s - _TIME_EPS
    link_ok = ((s["time_s"] - rs >= link_edge) & (re - s["time_s"] >= link_edge)).reindex(df.index)
    return track_ok, link_ok


def filter_ttc(
    df: pd.DataFrame, config: TTCConfig = TTCConfig(), tukey: bool = True
) -> Tuple[pd.DataFrame, Dict[str, float]]:
    """Apply the manuscript TTC filters in order; return kept rows and counts.

    ``df`` must come from :func:`compute_ttc`. Counts are observations
    retained after each step. ``tukey=False`` lets callers pool several
    videos before the per-site fence (see :func:`tukey_bounds`).
    """
    track_ok, link_ok = boundary_masks(df, config)
    steps = [
        ("pair_observations", df["prec_dist"].notna()),
        ("after_track_edge", track_ok),
        ("after_link_edge", link_ok),
        ("after_distance_gt_2m", df["prec_dist"] > config.min_distance_m),
        ("approaching", df["ttc_raw"].notna()),
        ("after_ttc_0_10s", df["ttc"].notna()),
    ]
    mask = pd.Series(True, index=df.index)
    counts: Dict[str, float] = {}
    for name, step in steps:
        mask &= step.fillna(False).astype(bool)
        counts[name] = int(mask.sum())
    if tukey and mask.any():
        lo, hi = tukey_bounds(df.loc[mask, "ttc"].to_numpy(), config.tukey_k)
        mask &= df["ttc"].between(lo, hi)
        counts.update(tukey_lo=lo, tukey_hi=hi, after_tukey=int(mask.sum()))
    return df[mask], counts


def ttc_statistics(df: pd.DataFrame) -> Dict[str, float]:
    """Summary statistics of the valid TTC values (SI table columns + shares)."""
    ttc = df["ttc"].dropna()
    if ttc.empty:
        return {}
    stats = {
        "count": int(len(ttc)),
        "mean": float(ttc.mean()),
        "std": float(ttc.std()),
        "median": float(ttc.median()),
        "p5": float(ttc.quantile(0.05)),
        "q1": float(ttc.quantile(0.25)),
        "q3": float(ttc.quantile(0.75)),
        "min": float(ttc.min()),
        "max": float(ttc.max()),
        "pct_under_1p5s": float((ttc < 1.5).mean() * 100),
        "pct_under_2s": float((ttc < 2).mean() * 100),
        "pct_under_3s": float((ttc < 3).mean() * 100),
        "pct_under_4s": float((ttc < 4).mean() * 100),
    }
    from .derive import track_keys

    pair_cols = [*track_keys(df), "preceding_id"]
    if set(pair_cols).issubset(df.columns):
        stats["unique_pairs"] = int(df.dropna(subset=["ttc"])[pair_cols].drop_duplicates().shape[0])
    return stats


def ttc_heatmap(
    df: pd.DataFrame, config: TTCConfig = TTCConfig()
) -> Tuple[np.ndarray, np.ndarray]:
    """Grid-average TTC over image coordinates.

    Returns ``(mean_ttc, counts)`` arrays of shape ``(grid, grid)``;
    cells without observations are ``NaN`` in ``mean_ttc``.
    """
    from .map_plots import grid_mean

    return grid_mean(df, "ttc", config.grid_size, config.min_cell_obs)


def plot_ttc_heatmap(
    heatmap: np.ndarray,
    counts: np.ndarray,
    output_path: str,
    config: TTCConfig = TTCConfig(),
    background_path: Optional[str] = None,
    label: str = "site",
) -> None:
    """Site-map TTC field in the DRIFT paper style.

    The mean-TTC grid is drawn over the aerial reference image with a
    dark stamp reporting the cell and observation counts (red = short
    TTC = high risk).
    """
    from .map_plots import IMAGE_EXTENT, map_axis, site_stamp

    fig = plt.figure(figsize=(8.6, 5.1), layout="constrained")
    ax = fig.add_subplot(1, 1, 1)
    map_axis(ax, background_path)
    im = ax.imshow(
        np.ma.masked_invalid(heatmap),
        extent=IMAGE_EXTENT,
        origin="upper",
        cmap="RdYlGn",
        vmin=0,
        vmax=config.max_ttc_s,
        alpha=0.82,
        interpolation="nearest",
    )
    cells = int(np.count_nonzero(counts > 0))
    observations = int(counts.sum())
    site_stamp(ax, f"Site {label}", f"{cells:,} cells · {observations:,} observations")
    colorbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01)
    colorbar.set_label("Mean time-to-collision, TTC (s)")
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def _closing_speed(dvx, dvy, dx, dy, dist) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.asarray(
            -(dvx * dx + dvy * dy) / np.where(dist > 1e-3, dist, np.nan)
        )


def pair_ttc_grid(
    df: pd.DataFrame, config: TTCConfig = TTCConfig()
) -> Tuple[np.ndarray, np.ndarray]:
    """Grid-average TTC pooled from preceding AND following gaps.

    This reproduces the original ``ttc-heatmap-<site>-2`` computation,
    which collected a TTC sample per vehicle pair in both directions
    before cell-averaging.
    """
    parts = []
    for prefix in ("prec", "foll"):
        cols = [f"{prefix}_{c}" for c in ("dist", "dx", "dy", "dvx", "dvy")]
        if not all(c in df.columns for c in cols):
            continue
        dist = df[cols[0]].to_numpy(dtype=float)
        closing = _closing_speed(
            df[cols[3]].to_numpy(dtype=float), df[cols[4]].to_numpy(dtype=float),
            df[cols[1]].to_numpy(dtype=float), df[cols[2]].to_numpy(dtype=float),
            dist,
        )
        ttc = np.where(
            (dist >= config.min_distance_m) & (closing > 0), dist / closing, np.nan
        )
        ttc[(ttc < 0) | (ttc > config.max_ttc_s)] = np.nan
        parts.append(pd.DataFrame({
            "center_x": df["center_x"], "center_y": df["center_y"], "pair_ttc": ttc,
        }))
    from .map_plots import grid_mean

    pooled = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(
        columns=["center_x", "center_y", "pair_ttc"]
    )
    return grid_mean(pooled, "pair_ttc", config.grid_size)


def plot_ttc_pixel_heatmap(
    heatmap: np.ndarray,
    counts: np.ndarray,
    output_path: str,
    config: TTCConfig = TTCConfig(),
    background_path: Optional[str] = None,
) -> None:
    """Original pixel-art TTC heatmap (``ttc-heatmap-<site>-2`` style).

    The aerial image is downsampled to the analysis grid so background
    and heatmap share one pixel lattice; cells with data are colored
    YlOrRd with a diverging norm centered at 5 s. No axes or colorbar,
    square canvas — exactly the legacy look.
    """
    from matplotlib.colors import TwoSlopeNorm

    grid = config.grid_size
    fig = plt.figure(figsize=(10, 10))
    ax = fig.add_subplot(1, 1, 1)
    if background_path:
        from PIL import Image

        with Image.open(background_path) as im:
            scaled = im.resize((grid, grid), Image.Resampling.LANCZOS)
        ax.imshow(scaled, extent=(0, grid, grid, 0))
    ax.imshow(
        np.ma.masked_where(counts == 0, heatmap),
        cmap="YlOrRd",
        norm=TwoSlopeNorm(vmin=0.0, vcenter=config.max_ttc_s / 2,
                          vmax=config.max_ttc_s),
        alpha=0.8,
        extent=(0, grid, grid, 0),
        interpolation="nearest",
    )
    ax.set_xlim(0, grid)
    ax.set_ylim(grid, 0)
    ax.axis("off")
    fig.savefig(output_path, dpi=250, bbox_inches="tight", pad_inches=0)
    plt.close(fig)


def plot_ttc_distribution(
    df: pd.DataFrame, output_path: str, bins: int = 20, title: str = "TTC distribution"
) -> None:
    """Histogram of TTC values with 2 s / 4 s risk reference lines."""
    ttc = df["ttc"].dropna()
    if ttc.empty:
        return
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.hist(ttc, bins=bins, color="steelblue", alpha=0.75, edgecolor="black")
    ax.axvline(2, color="red", linestyle="--", linewidth=2, label="High risk (<2 s)")
    ax.axvline(4, color="orange", linestyle="--", linewidth=2, label="Medium risk (<4 s)")
    ax.set_xlabel("Time-to-collision (s)")
    ax.set_ylabel("Frequency")
    ax.set_title(f"{title} (n={len(ttc):,}, mean={ttc.mean():.2f} s)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def run(
    input_path: str,
    output_dir: str,
    config: TTCConfig = TTCConfig(),
    label: str = "site",
    background_path: Optional[str] = None,
) -> Dict[str, float]:
    """Load trajectories, compute and filter TTC, write heatmap/histogram/CSV.

    ``input_path`` should hold one site: the Tukey fence is per site.
    """
    from .derive import prepare
    from .io import load_trajectories

    os.makedirs(output_dir, exist_ok=True)
    df = load_trajectories(
        input_path,
        columns=["track_id", "frame", "center_x", "center_y", "timestamp",
                 "preceding_id", "following_id", "kf_vx", "kf_vy",
                 "kf_speed_kmh", *REQUIRED_COLUMNS],
    )
    # Derives the gap columns from preceding_id for the raw HF release.
    df = prepare(df)
    df = compute_ttc(df, config)
    kept, counts = filter_ttc(df, config)
    summary = ttc_statistics(kept)
    stats = {**counts, **summary} if summary else {}

    heatmap, counts = ttc_heatmap(kept, config)
    plot_ttc_heatmap(
        heatmap, counts,
        os.path.join(output_dir, f"ttc_heatmap-{label}.png"), config,
        background_path=background_path, label=label,
    )
    # Legacy pixel-art variants: pair-pooled (-2) and from the df column.
    if "following_id" in df.columns and {"X", "vx"}.issubset(df.columns):
        from .derive import add_following_gap

        try:
            df = add_following_gap(df)
        except KeyError:
            pass
    pair_mean, pair_counts = pair_ttc_grid(df, config)
    plot_ttc_pixel_heatmap(
        pair_mean, pair_counts,
        os.path.join(output_dir, f"ttc-heatmap-{label}-2.png"),
        config, background_path=background_path,
    )
    plot_ttc_pixel_heatmap(
        heatmap, counts,
        os.path.join(output_dir, f"ttc_heatmap_from_df_{label}.png"),
        config, background_path=background_path,
    )
    plot_ttc_distribution(
        kept, os.path.join(output_dir, f"ttc_distribution_{label}.png"),
        title=f"TTC distribution — {label}",
    )
    events = kept[
        [c for c in ("source", "track_id", "preceding_id", "frame", "center_x", "center_y", "ttc", "prec_dist", "closing_speed") if c in kept.columns]
    ]
    events.to_csv(os.path.join(output_dir, f"ttc_events_{label}.csv"), index=False)
    return stats
