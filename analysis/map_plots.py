"""Shared helpers for map-overlay figures.

These reproduce the DRIFT paper figure style: the site's aerial
reference image as background, an analysis grid overlaid on the road,
and a dark stamp box ("Site A  730 cells · 150,897 observations") in
the top-left corner.
"""

from __future__ import annotations

from typing import Optional, Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# DRIFT source video resolution; positions are pixels in this frame.
IMAGE_EXTENT: Tuple[float, float, float, float] = (0.0, 3840.0, 2160.0, 0.0)


def map_axis(ax: plt.Axes, background_path: Optional[str]) -> None:
    """Style an axis as a site map, optionally with the aerial image."""
    if background_path:
        ax.imshow(plt.imread(background_path), extent=IMAGE_EXTENT)
    else:
        ax.set_facecolor("#E8E8E4")
    ax.set_xlim(IMAGE_EXTENT[0], IMAGE_EXTENT[1])
    ax.set_ylim(IMAGE_EXTENT[2], IMAGE_EXTENT[3])
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_color("white")
        spine.set_linewidth(0.6)


def site_stamp(ax: plt.Axes, label: str, detail: str = "") -> None:
    """Dark rounded stamp box in the top-left corner."""
    text = f"{label}  {detail}" if detail else label
    ax.text(
        0.02, 0.955, text,
        transform=ax.transAxes, ha="left", va="top",
        fontsize=11.5, fontweight="bold", color="white",
        bbox={"boxstyle": "round,pad=0.3", "facecolor": "#111827",
              "alpha": 0.84, "edgecolor": "white", "linewidth": 0.7},
    )


def grid_mean(
    df: pd.DataFrame,
    value_col: str,
    grid_size: int,
    min_samples: int = 1,
) -> Tuple[np.ndarray, np.ndarray]:
    """Grid-average a value over image coordinates.

    Returns ``(mean, counts)`` of shape ``(grid, grid)``; cells with
    fewer than ``min_samples`` observations are ``NaN`` in ``mean``.
    """
    data = df.dropna(subset=[value_col, "center_x", "center_y"])
    width, height = IMAGE_EXTENT[1], IMAGE_EXTENT[2]
    sums = np.zeros((grid_size, grid_size))
    counts = np.zeros((grid_size, grid_size))
    if not data.empty:
        x = np.clip((data["center_x"].to_numpy() / width * grid_size).astype(int),
                    0, grid_size - 1)
        y = np.clip((data["center_y"].to_numpy() / height * grid_size).astype(int),
                    0, grid_size - 1)
        np.add.at(sums, (y, x), data[value_col].to_numpy())
        np.add.at(counts, (y, x), 1)
    with np.errstate(invalid="ignore"):
        mean = np.where(counts >= min_samples, sums / np.maximum(counts, 1), np.nan)
    return mean, counts
