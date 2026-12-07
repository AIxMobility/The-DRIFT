"""Command-line interface for the DRIFT trajectory analyses.

Examples (run from the repository root)::

    python -m analysis ttc            --input data/H --output-dir out --label H
    python -m analysis lane-change    --input data/H --output-dir out --label H
    python -m analysis corridor-speed --input-root data --output-dir out \
        --georef final_georeferencing_A_I.json --shift-report corridor_v4_report.txt \
        --roi data/roi.json
    python -m analysis flow-density   --input data/I --output-dir out --roi data/roi.json --site I
    python -m analysis time-space     --input data/G/drone_10.csv data/G/drone_11.csv \
        --output-dir out --roi data/roi.json --site G --lanes A4 A5 A6 B1 B2 B3

``--input`` of ttc/lane-change/speed-heatmap accepts a CSV/Parquet file or a
directory of CSVs. Speeds use the manuscript frame-level definition with the
frame rate fitted per file from the ``timestamp`` column.
"""

from __future__ import annotations

import argparse

from . import corridor_speed, flow_density, lane_change, speed_map, time_space, ttc
from .corridor_speed import NOMINAL_MPP
from .derive import DeriveConfig


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="analysis",
        description="Traffic analyses for DRIFT drone trajectory data",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    def common(p: argparse.ArgumentParser) -> None:
        p.add_argument("--input", required=True,
                       help="Trajectory CSV/Parquet file or directory of CSVs")
        p.add_argument("--output-dir", default="outputs",
                       help="Directory for figures and CSV outputs")
        p.add_argument("--label", default="site",
                       help="Label used in output file names and titles")

    def background(p: argparse.ArgumentParser) -> None:
        p.add_argument("--background", default=None,
                       help="Aerial reference image (e.g. SiteA_ref_image.jpg) "
                            "drawn behind the map overlay")

    def scale(p: argparse.ArgumentParser) -> None:
        p.add_argument("--meters-per-pixel", type=float, default=NOMINAL_MPP,
                       help="Nominal image scale (default 350/3840 m/px)")

    p = sub.add_parser("ttc", help="Time-to-collision map field and distribution")
    common(p)
    background(p)
    p.add_argument("--max-ttc", type=float, default=10.0,
                   help="Ignore TTC values above this many seconds")

    p = sub.add_parser("lane-change", help="Lane-change detection and follower impact")
    common(p)
    background(p)
    p.add_argument("--fps", type=float, default=29.97,
                   help="Frame rate, fallback only when timestamps are absent")

    p = sub.add_parser("speed-heatmap", help="Mean-speed map field over the site")
    common(p)
    background(p)
    scale(p)
    p.add_argument("--grid-size", type=int, default=96,
                   help="Heatmap resolution (cells per axis)")

    p = sub.add_parser("corridor-speed",
                       help="Site speed table, 5-min weighted averages, corridor 10-m speed grid")
    p.add_argument("--input-root", required=True, help="Directory holding <site>/drone_<n>.csv")
    p.add_argument("--output-dir", default="outputs")
    p.add_argument("--georef", required=True, help="final_georeferencing_A_I.json")
    p.add_argument("--shift-report", required=True,
                   help="corridor_v4_report.txt with per-site translation refinement")
    p.add_argument("--roi", required=True, help="roi.json with lane/RoI polygons")
    p.add_argument("--sites", nargs="+", default=list("ABCDEFGHI"))
    p.add_argument("--cell-m", type=float, default=10.0, help="Grid cell size (m)")
    p.add_argument("--min-obs", type=int, default=3, help="Hide cells with fewer observations")
    scale(p)

    p = sub.add_parser("flow-density", help="Flow-density (Q-K) per lane RoI, Edie definitions")
    p.add_argument("--input", required=True, help="Directory of one site's drone_<n>.csv")
    p.add_argument("--output-dir", default="outputs")
    p.add_argument("--roi", required=True, help="roi.json with lane/RoI polygons")
    p.add_argument("--site", required=True, help="Site id (A-I)")
    p.add_argument("--interval", type=float, default=300.0, help="Aggregation interval (s)")
    scale(p)

    p = sub.add_parser("time-space", help="Per-lane time-space diagrams coloured by speed")
    p.add_argument("--input", required=True, nargs="+", help="One or more drone_<n>.csv of one site")
    p.add_argument("--output-dir", default="outputs")
    p.add_argument("--roi", required=True, help="roi.json with lane/RoI polygons")
    p.add_argument("--site", required=True, help="Site id (A-I)")
    p.add_argument("--lanes", required=True, nargs="+", help="Lane codes, e.g. A4 A5 A6 B1 B2 B3")
    p.add_argument("--label", default="site")
    scale(p)

    p = sub.add_parser(
        "download",
        help="Download one site's trajectories from Hugging Face "
             "(Hj-Lee/The-DRIFT)",
    )
    p.add_argument("--site", required=True, help="Site id (A-I)")
    p.add_argument("--local-dir", default="data",
                   help="Directory to download into")
    return parser


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)

    if args.command == "ttc":
        stats = ttc.run(args.input, args.output_dir,
                        ttc.TTCConfig(max_ttc_s=args.max_ttc), label=args.label,
                        background_path=args.background)
        if stats:
            print(f"TTC: n={stats['count']}, mean={stats['mean']:.2f} s, "
                  f"{stats['pct_under_2s']:.1f}% under 2 s")
        else:
            print("TTC: no valid values found")
    elif args.command == "lane-change":
        result = lane_change.run(args.input, args.output_dir,
                                 lane_change.LaneChangeConfig(fps=args.fps),
                                 label=args.label,
                                 background_path=args.background)
        print(f"Lane changes: {result['num_events']} events, "
              f"{result['num_impacts']} follower impacts")
    elif args.command == "speed-heatmap":
        cells = speed_map.run(
            args.input, args.output_dir,
            speed_map.SpeedMapConfig(grid_size=args.grid_size),
            derive_config=DeriveConfig(meters_per_pixel=args.meters_per_pixel),
            label=args.label, background_path=args.background,
        )
        print(f"Speed heatmap: {cells} cells with data")
    elif args.command == "corridor-speed":
        corridor_speed.apply_style()
        out = corridor_speed.run(args.input_root, args.output_dir, args.georef, args.shift_report,
                                 args.roi, args.meters_per_pixel, args.sites,
                                 cell_m=args.cell_m, min_obs=args.min_obs)
        print(out["table"].round(2).to_string(index=False))
    elif args.command == "flow-density":
        corridor_speed.apply_style()
        result = flow_density.run(args.input, args.output_dir, args.roi, args.site,
                                  args.meters_per_pixel, args.interval)
        print(f"Flow-density: {len(result)} interval x RoI points")
    elif args.command == "time-space":
        corridor_speed.apply_style()
        out = time_space.run(args.input, args.output_dir, args.roi, args.site, args.lanes,
                             args.meters_per_pixel, label=args.label)
        print(f"Time-space: {out.groupby(['source', 'track_id']).ngroups} track segments")
    elif args.command == "download":
        from .io import download_site

        path = download_site(args.site, args.local_dir)
        print(f"Downloaded site {args.site} to {path}")


if __name__ == "__main__":
    main()
