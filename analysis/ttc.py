"""Time-to-Collision (TTC) analysis.

TTC is the time until two vehicles would collide if both kept their
current velocity. It is computed against the preceding vehicle using the
gap columns published with the DRIFT trajectories: the closing speed is
the projection of the relative velocity onto the gap vector, and
``TTC = gap distance / closing speed`` whenever the pair is approaching.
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

    min_distance_m: float = 2.0   # gaps below this are tracking noise
    max_ttc_s: float = 10.0       # larger values carry no risk signal
    grid_size: int = 80           # heatmap resolution (cells per axis)
    image_resolution: Tuple[int, int] = (3840, 2160)  # source video (px)


def compute_ttc(df: pd.DataFrame, config: TTCConfig = TTCConfig()) -> pd.DataFrame:
    """Add ``closing_speed`` and ``ttc`` columns to a trajectory DataFrame.

    Rows without a valid approaching preceding vehicle get ``NaN`` TTC.
    """
    missing = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    if missing:
        raise KeyError(f"Missing columns required for TTC: {missing}")

    df = df.copy()
    dist = df["prec_dist"].to_numpy(dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        # Projection of relative velocity onto the gap direction;
        # positive means the follower is closing in.
        closing = -(
            df["prec_dvx"].to_numpy(dtype=float) * df["prec_dx"].to_numpy(dtype=float)
            + df["prec_dvy"].to_numpy(dtype=float) * df["prec_dy"].to_numpy(dtype=float)
        ) / np.where(dist > 1e-3, dist, np.nan)
    df["closing_speed"] = closing

    valid = (dist >= config.min_distance_m) & (closing > 0)
    ttc = np.full(len(df), np.nan)
    ttc[valid] = dist[valid] / closing[valid]
    ttc[(ttc < 0) | (ttc > config.max_ttc_s)] = np.nan
    df["ttc"] = ttc
    return df


def ttc_statistics(df: pd.DataFrame) -> Dict[str, float]:
    """Summary statistics of the valid TTC values."""
    ttc = df["ttc"].dropna()
    if ttc.empty:
        return {}
    return {
        "count": int(len(ttc)),
        "mean": float(ttc.mean()),
        "std": float(ttc.std()),
        "median": float(ttc.median()),
        "min": float(ttc.min()),
        "max": float(ttc.max()),
        "pct_under_2s": float((ttc < 2).mean() * 100),
        "pct_under_4s": float((ttc < 4).mean() * 100),
    }


def ttc_heatmap(
    df: pd.DataFrame, config: TTCConfig = TTCConfig()
) -> Tuple[np.ndarray, np.ndarray]:
    """Grid-average TTC over image coordinates.

    Returns ``(mean_ttc, counts)`` arrays of shape ``(grid, grid)``;
    cells without observations are ``NaN`` in ``mean_ttc``.
    """
    from .map_plots import grid_mean

    return grid_mean(df, "ttc", config.grid_size)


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
    """Load trajectories, compute TTC, and write heatmap/histogram/CSV."""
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
    stats = ttc_statistics(df)

    heatmap, counts = ttc_heatmap(df, config)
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
        df, os.path.join(output_dir, f"ttc_distribution_{label}.png"),
        title=f"TTC distribution — {label}",
    )
    events = df.dropna(subset=["ttc"])[
        [c for c in ("track_id", "frame", "center_x", "center_y", "ttc", "prec_dist", "closing_speed") if c in df.columns]
    ]
    events.to_csv(os.path.join(output_dir, f"ttc_events_{label}.csv"), index=False)
    return stats
