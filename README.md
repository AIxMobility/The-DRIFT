# The-DRIFT Dashboard Pipeline

This repository contains the DRIFT A-I trajectory transform, Re-ID stitching, QA, static dashboard pipeline, and standalone traffic analyses.

## Main Docs

- Dashboard deployment and rebuild runbook: `docs/drift-dashboard.md`
- ROI alignment workflow: `docs/drift-roi-alignment.md`
- Traffic analyses (TTC, lane change, flow-density, speed, time-space): `analysis/README.md`

## Traffic Analyses

`analysis/` provides ready-to-run analyses for the published trajectories
([`Hj-Lee/The-DRIFT`](https://huggingface.co/datasets/Hj-Lee/The-DRIFT) on
Hugging Face). From the repository root:

```bash
python -m analysis download      --site A --local-dir data
python -m analysis ttc           --input data/A --output-dir out --label A
python -m analysis lane-change   --input data/A --output-dir out --label A
python -m analysis flow-density  --input data/A --output-dir out --label A
python -m analysis speed-heatmap --input data/A --output-dir out --label A
python -m analysis time-space    --input data/A --output-dir out --label A
```

Outputs include site-map TTC fields (`ttc_heatmap-<site>`, legacy
`ttc-heatmap-<site>-2` / `ttc_heatmap_from_df_<site>` variants),
lane-change spatial density, `macro_qk_<site>` / `q-k-plot-<site>`
flow-density diagrams, `speed-heatmap-<site>`, and time-space diagrams
(per-lane via `--lane`). See `analysis/README.md` for the input schema,
calibration notes, and library usage.

## Dashboard Scope

`/drift-dashboard.html` is intentionally limited to:

- traffic-flow dashboard
- Re-ID QA

ROI viewing/alignment/editing remains separate from the root dashboard.

## Quick Serve

This slim checkout keeps the current dashboard data in `dashboard/reid_dashboard_data.json`:

```bash
python3 -m http.server 8765 --bind 0.0.0.0
```

Open:

```text
http://127.0.0.1:8765/drift-dashboard.html
```

## Rebuild Dashboard Data

See `docs/drift-dashboard.md` for the full sequence. Raw `data/` and intermediate `outputs/` are not kept in this slim checkout; copy them from storage before rebuilding:

1. install dependencies
2. transform raw DRIFT CSVs into global coordinates
3. combine parquet files
4. run Re-ID
5. analyze Re-ID anomalies
6. generate dashboard JSON
7. serve the static dashboard

Do not fabricate traffic, Re-ID, ROI, or QA metrics. Dashboard values must come from generated files.
