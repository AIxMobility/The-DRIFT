"""Site-map speed heatmap.

Grid-averaged vehicle speed drawn over the site's aerial reference
image — the ``speed-heatmap-<site>`` figure: green where traffic flows
freely, red where it crawls.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .derive import DeriveConfig, ensure_speed_kmh


@dataclass
class SpeedMapConfig:
    """Tunable parameters for the speed heatmap grid."""

    grid_size: int = 96      # heatmap resolution (cells per axis)
    min_samples: int = 5     # hide cells with fewer observations
    max_speed_kmh: float = 150.0  # rows above this are tracking errors


def speed_heatmap(
    df: pd.DataFrame, config: SpeedMapConfig = SpeedMapConfig()
) -> Tuple[np.ndarray, np.ndarray]:
    """Grid-average speed over image coordinates -> ``(mean, counts)``."""
    from .map_plots import grid_mean

    df = df[df["speed_kmh"] < config.max_speed_kmh]
    return grid_mean(df, "speed_kmh", config.grid_size, config.min_samples)


def plot_speed_heatmap(
    heatmap: np.ndarray,
    counts: np.ndarray,
    output_path: str,
    config: SpeedMapConfig = SpeedMapConfig(),
    background_path: Optional[str] = None,
    label: str = "site",
) -> None:
    """Render the speed heatmap in the DRIFT paper map style."""
    from .map_plots import IMAGE_EXTENT, map_axis, site_stamp

    valid = heatmap[np.isfinite(heatmap)]
    vmax = float(np.percentile(valid, 98)) if valid.size else 1.0
    fig = plt.figure(figsize=(8.6, 5.1), layout="constrained")
    ax = fig.add_subplot(1, 1, 1)
    map_axis(ax, background_path)
    im = ax.imshow(
        np.ma.masked_invalid(heatmap),
        extent=IMAGE_EXTENT,
        origin="upper",
        cmap="RdYlGn",
        vmin=0,
        vmax=vmax,
        alpha=0.82,
        interpolation="nearest",
    )
    cells = int(np.count_nonzero(counts >= config.min_samples))
    observations = int(counts.sum())
    site_stamp(ax, f"Site {label}", f"{cells:,} cells · {observations:,} observations")
    colorbar = fig.colorbar(im, ax=ax, fraction=0.03, pad=0.01)
    colorbar.set_label("Mean speed (km/h)")
    fig.savefig(output_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def run(
    input_path: str,
    output_dir: str,
    config: SpeedMapConfig = SpeedMapConfig(),
    derive_config: DeriveConfig = DeriveConfig(),
    label: str = "site",
    background_path: Optional[str] = None,
) -> int:
    """Load trajectories and write ``speed-heatmap-<label>.png``.

    Returns the number of grid cells with enough observations.
    """
    from .io import load_trajectories

    os.makedirs(output_dir, exist_ok=True)
    df = load_trajectories(
        input_path,
        columns=["track_id", "frame", "center_x", "center_y", "timestamp",
                 "kf_vx", "kf_vy", "kf_speed", "kf_speed_kmh"],
    )
    df = ensure_speed_kmh(df, derive_config)
    heatmap, counts = speed_heatmap(df, config)
    plot_speed_heatmap(
        heatmap, counts,
        os.path.join(output_dir, f"speed-heatmap-{label}.png"),
        config, background_path=background_path, label=label,
    )
    return int(np.count_nonzero(counts >= config.min_samples))
