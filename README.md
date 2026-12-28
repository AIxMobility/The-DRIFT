# The DRIFT Open Dataset

**DRIFT (DRone-derived Intelligence For Traffic analysis)** is an open dataset of synchronized vehicle trajectories recorded by nine drones at nine sites (Sites A–I) along a continuous 2.6-km signalized urban arterial in Daejeon, South Korea. The drones hovered at about 250 m and recorded three flights on 16 November 2022 in 4K video at 29.97 fps. This repository holds the code used to build the trajectories (stabilization, detection and tracking, lane assignment), the detection model, and standalone traffic analyses. The data are published on Hugging Face.

- **Dataset (version 2)**: [huggingface.co/datasets/Hj-Lee/The-DRIFT](https://huggingface.co/datasets/Hj-Lee/The-DRIFT)
- **Earlier preprint (version 1)**: [arXiv:2504.11019](https://arxiv.org/abs/2504.11019)

## Data

Version 2 contains 160 trajectory CSV files (one per video, in folders `A` … `I`) with 47,815,000 rows and 81,699 site-level tracks, a table of site image scales (`scales.csv`), cross-site vehicle identities and clock offsets (`linked_ids/`), lane polygons (`roi/`), and the linked vehicles as corridor trajectories on a 0.5-s grid with overlapping views merged (`corridor/corridor_trajectories.csv`, 2,026,119 rows); about 27 GB in total. 13,063 vehicle identities link 47,933 tracks across sites, and 109 vehicles were observed at all nine sites.

Every version 1 column (pixel coordinates) is kept unchanged; version 2 appends corridor coordinates in meters, WGS84 coordinates, box sizes in meters, a corrected vehicle length, lane and leader–follower assignments from registered positions, a cross-site vehicle identity (`vehicle_id`), and the recording time on the common clock of the flight (`timestamp_common`). Column definitions, file contents, site scales, and positional accuracy are documented in the [dataset card](https://huggingface.co/datasets/Hj-Lee/The-DRIFT).

## Getting and using the data

```python
import numpy as np
import pandas as pd
from huggingface_hub import snapshot_download

root = snapshot_download("Hj-Lee/The-DRIFT", repo_type="dataset",
                         allow_patterns=["B/*", "linked_ids/*", "scales.csv"])

df = pd.read_csv(f"{root}/B/drone_1.csv")          # one video of Site B

# Common clock of the flight (timestamp + clock offset of the video file), in seconds
df["t_s"] = pd.to_timedelta(df.timestamp_common).dt.total_seconds()

# Cross-site vehicle identity: the vehicle_id column (NaN for tracks seen at this site only)
lt = pd.read_csv(f"{root}/linked_ids/linked_tracks.csv")

# Speed over 0.5 s from the corridor coordinates (meters)
def speed_kmh(g, dt=0.5):
    g = g.sort_values("t_s")
    t, e, n = g.t_s.to_numpy(), g.east_m.to_numpy(), g.north_m.to_numpy()
    j = np.searchsorted(t, t + dt)
    ok = j < len(t)
    v = np.full(len(t), np.nan)
    v[ok] = np.hypot(e[j[ok]] - e[ok], n[j[ok]] - n[ok]) / (t[j[ok]] - t[ok]) * 3.6
    return pd.Series(v, index=g.index)

df["speed_kmh"] = df.groupby("track_id", group_keys=False).apply(speed_kmh)

# All tracks of one vehicle along the corridor
vid = df.vehicle_id.dropna().iloc[0]
print(lt[lt.vehicle_id == vid][["site", "file", "track_id"]])
```

- **Common clock.** `timestamp` (`HH:MM:SS.mmm`) is the onboard clock of each drone; the drone clocks differ by up to several seconds. `timestamp_common` adds the clock offset of the video file (also listed in `linked_ids/clock_offsets_file.csv`) and is the column to use when comparing sites. Common times are comparable only within one flight (sessions `S1_0732`, `S2_0811`, `S3_0855`). Use timestamps, not frame indices, for time intervals: six third-flight videos at Site B (`B/drone_13`–`B/drone_16`, `B/drone_19`, `B/drone_20`) are at 59.94 fps.
- **Metric coordinates.** `east_m`, `north_m` are meters east and north of 127.355°E, 36.363°N; `lon`, `lat` are WGS84. Metric distances equal pixel distances multiplied by the site scale in `scales.csv`. The coordinates are referenced to the NGII national aerial orthophoto and are suitable for mapping and combining sites, not as surveyed positions.
- **Cross-site identities.** Rows with the same `vehicle_id` belong to the same vehicle in every site file; `track_id` is numbered separately in each video file and is unique only within it. `vehicle_id` is empty for vehicles seen at a single site. `linked_ids/linked_tracks.csv` lists the same assignment, one row per track. Where adjacent views overlap, a vehicle appears in two files at the same `timestamp_common` with positions a few meters apart; when joining files, keep one view in the overlap or average the two. Sites G and H do not overlap. In `linked_ids/*.csv` and `scales.csv` the site is `A` … `I` and the file is e.g. `drone_1`; in the trajectory files `site` is `Site A` … `Site I`.
- **Lanes and leaders.** Use `lane_v2`, `preceding_id_v2`, and `following_id_v2`, which come from registered positions. Leaders and followers are not assigned in intersection ROIs.
- **Speeds.** At 29.97 fps and about 0.09 m per pixel, one pixel of frame-to-frame jitter is about 10 km/h; difference or smooth positions over about 0.5 s, as in the example.
- **Re-registered videos.** In seven first-flight videos (`F/drone_1`–`F/drone_5`, `G/drone_4`, `G/drone_5`), the version 1 pixel fields are in video-frame coordinates and do not match `roi/roi.json`; the version 2 columns use registered positions (`coord_source = reregistered_to_reference_frame`).
- **Vehicle length.** Detector boxes of vehicles oblique to the image axes are too long and too narrow, so `width_m`/`height_m` overstate length; use `length_m_corrected`.

## Repository layout

| Path | Content |
|---|---|
| `preprocessing/` | Trajectory-building pipeline. Video stabilization to a site reference frame (`stabilization.sh`, `stabilization.py`, `stabilize_video.py`, `stabilo.py`, `stabilo_utils.py`, `script_utils.py`, `default.yaml`; adapted from [Stabilo](https://github.com/rfonod/stabilo), MIT License); oriented-box detection and tracking (`detect_and_track.py`), JSON-to-CSV conversion (`json_to_csv.py`), and lane assignment from lane polygons (`lane.py`, `roi.json`), run together by `extraction.sh` / `extraction.py`; zone-by-zone alignment of the Site F and G videos (`geoalign_roi.json`, `geoalign_transformation.ipynb`). See `preprocessing/README.md`. |
| `model/` | YOLO11s oriented-bounding-box detector weights (`YOLO11OBBm.pt`, a YOLO11s-OBB model), training script (`train.py`), dataset configs (`data.yaml`, `drone_data.yaml`; classes bus, car, truck), and sample train/valid/test images with labels. |
| `analysis/` | Standalone traffic analyses of the published trajectories: time-to-collision, lane change, flow-density (Q-K), speed heatmap, time-space diagram, and corridor speed profile. See `analysis/README.md`. |
| `tests/` | Tests of the analysis rules (`test_analysis_rules.py`) and frame-level speed computation (`test_corridor_speed.py`). |
| `utils/` | Helper scripts: JSON-to-CSV conversion (`convert.py`) and frame extraction from video (`video_to_frame.py`). |
| `data/` | Sample video clip (`sample_video/`) and a representative image of each site (`site_images/`). The trajectories are on Hugging Face. |
| `index.html`, `od_small.mp4`, `stabilization.mp4` | Demo page and videos of detection and stabilization. |
| `requirements.txt` | Python dependencies. |

### Traffic analyses

From the repository root:

```bash
python -m analysis download      --site A --local-dir data
python -m analysis ttc           --input data/A --output-dir out --label A
python -m analysis lane-change   --input data/A --output-dir out --label A
python -m analysis flow-density  --input data/A --output-dir out --roi preprocessing/roi.json --site A
python -m analysis speed-heatmap --input data/A --output-dir out --label A
python -m analysis time-space    --input data/A/drone_2.csv --output-dir out --roi preprocessing/roi.json --site A --lanes A4 A5 A6 --label A
```

See `analysis/README.md` for the input schema, calibration notes, and library usage.

## License

[Creative Commons Attribution 4.0 International (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). See `LICENSE`. The stabilization code adapted from Stabilo is under the MIT License.

## Citation

If you use DRIFT, please cite the dataset:

```bibtex
@misc{drift_data,
  title        = {The {DRIFT} Open Dataset},
  author       = {Lee, Hyejin and Hong, Seokjun and Noh, Byeongjoon and Yeo, Hwasoo},
  howpublished = {Hugging Face},
  url          = {https://huggingface.co/datasets/Hj-Lee/The-DRIFT},
  note         = {Version 2}
}
```

Earlier preprint (version 1):

```bibtex
@misc{lee2025driftopendatasetdronederived,
  title         = {DRIFT open dataset: A drone-derived intelligence for traffic analysis in urban environment},
  author        = {Hyejin Lee and Seokjun Hong and Jeonghoon Song and Haechan Cho and Zhixiong Jin
                   and Byeonghun Kim and Joobin Jin and Jaegyun Im and Byeongjoon Noh and Hwasoo Yeo},
  year          = {2025},
  eprint        = {2504.11019},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV},
  url           = {https://arxiv.org/abs/2504.11019}
}
```
