"""Command-line interface for the DRIFT trajectory analyses.

Examples (run from the ``analysis/`` directory)::

    python -m analysis ttc          --input data/siteH --output-dir out --label H
    python -m analysis lane-change  --input data/siteH --output-dir out --label H
    python -m analysis flow-density --input data/siteH --output-dir out --label H \
        --road-lengths roi_lanes.json --site H
    python -m analysis time-space   --input data/siteG --output-dir out --label G \
        --x-col X --y-col Y

``--input`` accepts a single CSV/Parquet file or a directory of CSVs.
"""

from __future__ import annotations

import argparse

from . import flow_density, lane_change, speed_map, time_space, ttc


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

    p = sub.add_parser("ttc", help="Time-to-collision map field and distribution")
    common(p)
    background(p)
    p.add_argument("--max-ttc", type=float, default=10.0,
                   help="Ignore TTC values above this many seconds")

    p = sub.add_parser("lane-change", help="Lane-change detection and follower impact")
    common(p)
    background(p)
    p.add_argument("--fps", type=int, default=30, help="Video frame rate")

    p = sub.add_parser("speed-heatmap", help="Mean-speed map field over the site")
    common(p)
    background(p)
    p.add_argument("--grid-size", type=int, default=96,
                   help="Heatmap resolution (cells per axis)")

    p = sub.add_parser("flow-density", help="Flow-density (Q-K) diagrams per zone")
    common(p)
    p.add_argument("--interval", type=int, default=5,
                   help="Aggregation interval in seconds")
    p.add_argument("--fps", type=int, default=30, help="Video frame rate")
    p.add_argument("--road-lengths", default=None,
                   help="Path to roi_lanes.json with per-zone road lengths")
    p.add_argument("--site", default=None,
                   help="Site key inside the road-lengths file")

    p = sub.add_parser("time-space", help="Time-space diagram colored by speed")
    common(p)
    p.add_argument("--fps", type=int, default=30, help="Video frame rate")
    p.add_argument("--x-col", default="X", help="X position column")
    p.add_argument("--y-col", default="Y", help="Y position column")
    p.add_argument("--meters-per-unit", type=float, default=1.0,
                   help="Scale from position units to meters")
    p.add_argument("--meters-per-pixel", type=float, default=0.09,
                   help="Pixel-to-meter scale used when deriving X/Y "
                        "from center_x/y (raw Hugging Face data)")
    p.add_argument("--lane", default=None,
                   help="Restrict to one lane label (e.g. A6) for a "
                        "per-lane time-space diagram")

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
            label=args.label, background_path=args.background,
        )
        print(f"Speed heatmap: {cells} cells with data")
    elif args.command == "flow-density":
        stats = flow_density.run(
            args.input, args.output_dir,
            road_lengths_json=args.road_lengths, site_id=args.site,
            config=flow_density.FlowDensityConfig(
                time_interval_s=args.interval, fps=args.fps),
            label=args.label,
        )
        print(f"Flow-density: capacity stats for {len(stats)} zones")
    elif args.command == "time-space":
        inc, dec = time_space.run(
            args.input, args.output_dir,
            time_space.TimeSpaceConfig(fps=args.fps),
            x_col=args.x_col, y_col=args.y_col,
            meters_per_unit=args.meters_per_unit,
            meters_per_pixel=args.meters_per_pixel, label=args.label,
            lane=args.lane,
        )
        print(f"Time-space: {inc} increasing / {dec} decreasing tracks")
    elif args.command == "download":
        from .io import download_site

        path = download_site(args.site, args.local_dir)
        print(f"Downloaded site {args.site} to {path}")


if __name__ == "__main__":
    main()
