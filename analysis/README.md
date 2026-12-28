# DRIFT Trajectory Analyses

Standalone traffic analyses for the DRIFT drone trajectory dataset:

| Analysis | Module | Key outputs |
|---|---|---|
| Time-to-collision (TTC) | `analysis.ttc` | `ttc_heatmap-<site>.png` map field over the aerial image, legacy pixel-art variants `ttc-heatmap-<site>-2.png` (preceding+following pairs) and `ttc_heatmap_from_df_<site>.png`, TTC histogram, per-event CSV |
| Lane change | `analysis.lane_change` | `lane_change_density-<site>.png` spatial event density over the aerial image, follower speed-profile figure, speed-drop scatter, event CSV |
| Flow-density (Q-K) | `analysis.flow_density` | `macro_qk_<site>.png` site-level Q-K diagram, `q-k-plot-<site>.png` per-zone Q-K colored by speed, capacity CSV |
| Speed heatmap | `analysis.speed_map` | `speed-heatmap-<site>.png` mean-speed map field over the aerial image |
| Time-space diagram | `analysis.time_space` | Station-time diagram colored by speed, split by travel direction |

Map-overlay figures accept `--background <SiteX_ref_image.jpg>` to draw the
site's aerial reference image behind the analysis grid (omit it for a plain
background).

## Requirements

Python ≥ 3.10 with `numpy`, `pandas`, `matplotlib` (already included in this
repository's `requirements.txt`; `huggingface_hub` only for downloading).

## Getting the data

The DRIFT trajectories are published on Hugging Face as
[`Hj-Lee/The-DRIFT`](https://huggingface.co/datasets/Hj-Lee/The-DRIFT),
laid out as `<site>/drone_<n>.csv` for sites A–I:

```bash
python -m analysis download --site A --local-dir data
python -m analysis ttc --input data/A --output-dir out --label A
```

The published tables are raw per-frame detections (pixel positions,
lane labels, preceding/following ids, wall-clock timestamps). Everything
else the analyses need — metric positions, smoothed velocities, speeds,
preceding-vehicle gaps — is derived automatically by
`analysis.derive` when missing, so both the raw release and
internally processed exports (with `kf_*` columns) work unchanged.

> **Image scale.** Derived speeds, flows, and distances use the site scale
> of DRIFT v2 (`scales.csv`, 0.0900–0.0911 m/px at Sites A–H and
> 0.1048 m/px at Site I) unless `--meters-per-pixel` is given; TTC and
> lane-change detection are scale-invariant. In the seven re-registered
> videos (`F/drone_1`–`F/drone_5`, `G/drone_4`, `G/drone_5`), whose version 1
> pixel fields are in video-frame coordinates, positions are taken from the
> v2 registered coordinates (`east_m`, `north_m`) and lanes from `lane_v2`.

## Input format

One row per vehicle per frame (CSV or Parquet). Columns used per analysis:

| Column | Used by | Meaning |
|---|---|---|
| `track_id`, `frame` | all | vehicle id, frame index |
| `center_x`, `center_y` | ttc, lane-change, time-space | position (image px; metric `X`/`Y` also work via `--x-col/--y-col`) |
| `lane` | lane-change, flow-density | lane label, zone letter + lane number (e.g. `A2`) |
| `kf_vx`, `kf_vy` or `kf_speed_kmh` | lane-change, flow-density, time-space | Kalman-filtered velocity / speed |
| `prec_dist`, `prec_dx`, `prec_dy`, `prec_dvx`, `prec_dvy` | ttc | gap and relative velocity to the preceding vehicle |
| `following_id` | lane-change | follower's track id |
| `timestamp` | time-space (optional) | seconds; falls back to `frame / fps` |

## Usage

From this `analysis/` directory (`--input` is a CSV/Parquet file or a
directory of CSVs):

```bash
python -m analysis ttc           --input /path/to/siteH --output-dir out --label H \
    --background SiteH_ref_image.jpg
python -m analysis lane-change   --input /path/to/siteH --output-dir out --label H \
    --background SiteH_ref_image.jpg
python -m analysis speed-heatmap --input /path/to/siteH --output-dir out --label H \
    --background SiteH_ref_image.jpg
python -m analysis flow-density  --input /path/to/siteH --output-dir out --label H \
    --road-lengths /path/to/roi_lanes.json --site H
python -m analysis time-space    --input /path/to/siteG --output-dir out --label G
```

Or as a library:

```python
from analysis import ttc, flow_density
from analysis.io import load_trajectories

df = ttc.compute_ttc(load_trajectories("siteH_csvs/"))
print(ttc.ttc_statistics(df))

qk = flow_density.compute_flow_density(load_trajectories("siteH_csvs/"))
print(flow_density.capacity_statistics(qk))
```

Every parameter (frame rate, aggregation interval, TTC cap, grid size, …)
is exposed through the per-module `*Config` dataclasses and CLI flags —
no paths or site lists are hard-coded.

## Method notes

- **TTC** is computed against the preceding vehicle: closing speed is the
  projection of relative velocity onto the gap vector; `TTC = gap /
  closing speed` when approaching, capped at `--max-ttc` (default 10 s).
- **Flow-density** follows Edie's generalized definitions on fixed time
  windows: density = mean vehicles present / (road length × lanes), flow =
  density × space-mean speed. Zone road lengths come from `roi_lanes.json`;
  lane counts default to the distinct lanes observed per zone.
- **Time-space** projects positions onto the first principal component of
  the site's point cloud (the road axis) to obtain a station coordinate;
  tracks are split by station direction and subsampled for plotting.
