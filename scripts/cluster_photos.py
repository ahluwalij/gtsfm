"""Group geotagged photos and write clusters.json and an offline clusters.html."""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from visualization.photo_clusters import cluster_photos


def _seconds(value: str) -> float:
    """Convert a command-line duration to seconds.

    Args:
        value: Seconds or a number followed by s, m, h or d.

    Returns:
        Duration in seconds.
    """
    units = {"s": 1, "m": 60, "h": 3600, "d": 86400}
    suffix = value[-1:].lower()
    return float(value[:-1]) * units[suffix] if suffix in units else float(value)


def _html(report: dict[str, Any]) -> str:
    """Draw a shared time axis and a longitude-latitude scatter plot.

    Args:
        report: Output of cluster_photos.

    Returns:
        A standalone HTML document.
    """
    totals = report["totals"]
    header = f"""<!doctype html>
<html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Photo clusters</title>
<style>
body {{font:16px system-ui;color:#173645;max-width:920px;margin:3rem auto;padding:0 1rem}}
svg {{background:#eef5f6;width:100%;border-radius:8px}}
text {{font-size:14px;fill:#173645}}
line {{stroke:#007a78;stroke-width:9;stroke-linecap:round}}
circle {{fill:#007a78;stroke:white;stroke-width:2}}
table {{width:100%;font-size:14px;text-align:left;border-collapse:collapse}}
td,th {{padding:8px;border-bottom:1px solid #ccdadd}}
</style>
<h1>Photo clusters</h1>
<p>{totals['clusters']} clusters &middot; {totals['clustered']} photos grouped &middot;
{totals['unplaced']} unplaced</p>"""
    clusters = report["clusters"]
    if not clusters:
        return header + "<p>No clusters met the criteria.</p></html>"

    first = datetime.fromisoformat(clusters[0]["start"])
    last = datetime.fromisoformat(clusters[-1]["end"])
    span = (last - first).total_seconds() or 1
    lats = [c["centroid"]["lat"] for c in clusters]
    lons = [c["centroid"]["lon"] for c in clusters]
    mid_lat = (min(lats) + max(lats)) / 2
    mid_lon = (min(lons) + max(lons)) / 2
    scale = max((max(lons) - min(lons)) / 740, (max(lats) - min(lats)) / 270) or 1
    timeline, points, rows = [], [], []
    for c, lat, lon in zip(clusters, lats, lons):
        label = f"#{c['id']}"
        start = (datetime.fromisoformat(c["start"]) - first).total_seconds()
        left = 60 + 730 * start / span
        right = left + 730 * c["duration_seconds"] / span
        y = 24 + 28 * (c["id"] - 1)
        timeline.append(f'<text x="10" y="{y + 5}">{label}</text><line x1="{left}" x2="{right}" y1="{y}" y2="{y}"/>')
        x, y = 410 + (lon - mid_lon) / scale, 170 - (lat - mid_lat) / scale
        points.append(
            f'<circle cx="{x}" cy="{y}" r="7"><title>{lat:.6f}, {lon:.6f}</title></circle>'
            f'<text x="{x + 9}" y="{y - 6}">{label}</text>'
        )
        rows.append(
            f"<tr><td>{label}</td><td>{c['count']}</td><td>{c['start']}</td>"
            f"<td>{c['duration_seconds']:g}</td><td>{lat:.6f}, {lon:.6f}</td></tr>"
        )
    return header + f"""
<h2>Timeline</h2><p>{first.isoformat()} to {last.isoformat()}</p>
<svg viewBox="0 0 820 {28 * len(clusters) + 20}">{''.join(timeline)}</svg>
<h2>GPS centroids</h2><p>North is up. Longitude increases to the right.</p>
<svg viewBox="0 0 820 340">{''.join(points)}</svg>
<table><tr><th>Cluster</th><th>Photos</th><th>Start (UTC)</th><th>Seconds</th><th>Latitude, longitude</th></tr>
{''.join(rows)}</table></html>"""


def main() -> None:
    """Parse clustering limits and write both reports to the output directory."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("."), help="Report directory")
    parser.add_argument("--max-time-gap", type=_seconds, default=1800, help="Seconds or a duration such as 30m")
    parser.add_argument("--gps-radius", type=float, default=100, help="Centroid radius in meters")
    parser.add_argument("--min-count", type=int, default=2, help="Minimum photos per cluster")
    args = parser.parse_args()
    try:
        report = cluster_photos(args.folder, args.max_time_gap, args.gps_radius, args.min_count)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "clusters.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        (args.output_dir / "clusters.html").write_text(_html(report), encoding="utf-8")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
