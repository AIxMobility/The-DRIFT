"""Trajectory data loading utilities for The-DRIFT analysis package.

The DRIFT trajectory tables are plain CSV (or Parquet) files with one row
per vehicle per frame. The analyses in this package rely on a subset of
the published columns:

    track_id      vehicle identifier
    frame         frame index (video frame rate, typically 30 fps)
    center_x/y    image-plane position (pixels)
    lane          lane label such as ``A1`` (zone letter + lane number)
    kf_vx/kf_vy   Kalman-filtered velocity components (m/s)
    kf_speed_kmh  Kalman-filtered speed (km/h)
    prec_*        preceding-vehicle gap columns (distance & relative velocity)
    following_id  track_id of the following vehicle, if any
"""

from __future__ import annotations

import glob
import json
import os
from typing import Dict, List, Optional

import numpy as np
import pandas as pd

# Site image scales (m/px) from ``scales.csv`` of DRIFT v2.
SITE_MPP = {"A": 0.09103, "B": 0.090356, "C": 0.090706, "D": 0.090522, "E": 0.090364,
            "F": 0.08998, "G": 0.090248, "H": 0.091127, "I": 0.104757}
# (east_m, north_m, 1) -> site reference-frame pixel: inverse of the v2 pixel-to-corridor
# map of each site, fitted to the v2 tables (residual < 0.01 px).
EN_TO_REF_PX = {
    "A": ((-8.373950757, -7.110202916, 14831.5096), (-7.110203591, 8.373950123, 4939.5488)),
    "B": ((-9.561856500, -5.572855049, 12356.2356), (-5.572856239, 9.561855517, 2916.6416)),
    "C": ((-9.357199759, -5.829786195, 8848.7894), (-5.829785465, 9.357192707, 3137.7183)),
    "D": ((-9.137603341, -6.208155266, 5255.3189), (-6.208155129, 9.137605514, 3543.3268)),
    "E": ((-10.074456769, -4.579229959, 2041.7976), (-4.579230149, 10.074456724, 3463.2843)),
    "F": ((-11.016879144, -1.462443331, -436.2838), (-1.462442733, 11.016878573, 4026.0368)),
    "G": ((-10.769331336, 2.607987881, -2478.4522), (2.607990565, 10.769330746, 5115.6289)),
    "H": ((-10.076884444, 4.345069190, -5604.2210), (4.345068622, 10.076884079, 5830.2787)),
    "I": ((-8.720530699, 3.882786167, -5770.0880), (3.882785584, 8.720530321, 5496.7407)),
}
# Extra v2 columns read alongside any requested subset (skipped when absent).
V2_COLUMNS = ["site", "east_m", "north_m", "coord_source", "lane_v2"]


def site_mpp(site: pd.Series) -> np.ndarray:
    """Site scale (m/px) for ``site`` values such as ``'Site F'``."""
    return site.astype(str).str[-1].map(SITE_MPP).to_numpy(float)


def to_reference_frame(df: pd.DataFrame) -> pd.DataFrame:
    """Put DRIFT v2 rows on the site reference frame (in place).

    In the seven re-registered videos (``coord_source``) the version 1 pixel
    fields are in video-frame coordinates: their ``center_x/y`` are replaced by
    the registered position from ``east_m/north_m``, and ``lane`` by
    ``lane_v2`` (identical to ``lane`` in all other videos). Version 1 tables
    are returned unchanged.
    """
    if {"coord_source", "center_x", "center_y"}.issubset(df.columns):
        rereg = (df["coord_source"] == "reregistered_to_reference_frame").to_numpy()
        for site in pd.unique(df.loc[rereg, "site"]):
            sel = rereg & (df["site"] == site).to_numpy()
            m = np.asarray(EN_TO_REF_PX[str(site)[-1]])
            en = df.loc[sel, ["east_m", "north_m"]].to_numpy(float)
            df.loc[sel, ["center_x", "center_y"]] = en @ m[:, :2].T + m[:, 2]
    if {"lane", "lane_v2"}.issubset(df.columns):
        df["lane"] = df["lane_v2"]
    return df


def load_trajectories(
    path: str,
    columns: Optional[List[str]] = None,
) -> pd.DataFrame:
    """Load trajectory data from a CSV file, a Parquet file, or a directory.

    When ``path`` is a directory every ``*.csv`` file inside it is loaded and
    concatenated. Requested columns that are absent from a file are skipped
    instead of raising, so the same call works across sites with slightly
    different column sets.

    Args:
        path: CSV/Parquet file or a directory containing CSV files.
        columns: Optional column subset to load (reduces memory usage).

    Returns:
        A single concatenated DataFrame (empty if nothing could be loaded).
    """
    if os.path.isdir(path):
        files = sorted(glob.glob(os.path.join(path, "*.csv")))
    else:
        files = [path]

    if not files:
        raise FileNotFoundError(f"No CSV files found in {path}")

    frames: List[pd.DataFrame] = []
    for file_path in files:
        if file_path.endswith(".parquet"):
            cols = None
            if columns:
                import pyarrow.parquet as pq

                names = pq.read_schema(file_path).names
                cols = [c for c in dict.fromkeys([*columns, *V2_COLUMNS]) if c in names]
            frames.append(to_reference_frame(pd.read_parquet(file_path, columns=cols)))
            continue
        if columns:
            available = pd.read_csv(file_path, nrows=0).columns
            usecols = [c for c in dict.fromkeys([*columns, *V2_COLUMNS]) if c in available]
            frames.append(to_reference_frame(pd.read_csv(file_path, usecols=usecols)))
        else:
            frames.append(to_reference_frame(pd.read_csv(file_path)))

    if len(frames) > 1:
        # track_id values repeat across the videos of one site; keep the file in the key.
        for file_path, frame in zip(files, frames):
            frame["source"] = os.path.splitext(os.path.basename(file_path))[0]
    return pd.concat(frames, ignore_index=True)


def load_roi(roi_json_path: str, site_id: str) -> Dict:
    """Load ROI polygons for one site from a ``RoI.json`` file.

    The file maps ``"Site <id>"`` keys to zone dictionaries, each zone
    mapping lane names to polygon vertex lists in image coordinates.

    Returns an empty dict when the site is missing.
    """
    with open(roi_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data.get(f"Site {site_id}", {})


def load_road_lengths(road_json_path: str, site_id: str) -> Dict[str, float]:
    """Load per-zone road lengths (km) from a ``roi_lanes.json`` file.

    Lengths are stored in meters under ``<site>/zones`` and returned in
    kilometers, as required by the flow-density computation.
    """
    with open(road_json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    zones = data.get(site_id, {}).get("zones", {})
    return {zone: length / 1000.0 for zone, length in zones.items()}


def zone_from_lane(lane: str) -> str:
    """Return the zone letter of a lane label (``'A2'`` -> ``'A'``).

    Case-insensitive: the published tables mix cases (``'c3'`` == ``'C3'``).
    """
    lane = str(lane).strip()
    return lane[0].upper() if lane else ""


HF_REPO_ID = "Hj-Lee/The-DRIFT"


def download_site(site_id: str, local_dir: str = "data") -> str:
    """Download one site's trajectory CSVs from the Hugging Face dataset.

    The published dataset (``Hj-Lee/The-DRIFT``) stores raw trajectories
    as ``<site>/drone_<n>.csv``. Returns the local directory containing
    the downloaded CSVs, ready to pass as ``--input``.
    """
    from huggingface_hub import snapshot_download

    root = snapshot_download(
        HF_REPO_ID,
        repo_type="dataset",
        allow_patterns=[f"{site_id}/*"],
        local_dir=local_dir,
    )
    return os.path.join(root, site_id)
