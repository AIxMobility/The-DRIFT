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

import pandas as pd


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
            frames.append(pd.read_parquet(file_path, columns=columns))
            continue
        if columns:
            available = pd.read_csv(file_path, nrows=0).columns
            usecols = [c for c in columns if c in available]
            frames.append(pd.read_csv(file_path, usecols=usecols))
        else:
            frames.append(pd.read_csv(file_path))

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
