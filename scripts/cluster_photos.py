"""Group geotagged photos and write clusters.json and an offline clusters.html."""

from __future__ import annotations

import argparse
import base64
import html
import io
import json
import logging
import math
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image, ImageOps

from visualization.photo_clusters import IMAGE_SUFFIXES, cluster_photos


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


PALETTE = ["#007a78", "#d1495b", "#edae49", "#3d5a80", "#7b4b94", "#2a9d8f", "#e76f51", "#588157", "#bc6c25", "#4361ee"]


def _esc(value: Any) -> str:
    """Escape text for HTML.

    Args:
        value: Any value, converted with str.

    Returns:
        Escaped text.
    """
    return html.escape(str(value), quote=True)


def _duration(seconds: float) -> str:
    """Format a duration for people.

    Args:
        seconds: Duration in seconds.

    Returns:
        Text such as "45 s", "12 min" or "1 h 05 min".
    """
    seconds = int(round(seconds))
    if seconds < 60:
        return f"{seconds} s"
    minutes = seconds // 60
    if minutes < 60:
        return f"{minutes} min"
    return f"{minutes // 60} h {minutes % 60:02d} min"


def _thumbnail(path: Path, side: int = 160) -> str | None:
    """Make a small square JPEG data URI, honoring the EXIF orientation.

    Args:
        path: Image file.
        side: Output side length in pixels.

    Returns:
        A data URI, or None if the image cannot be decoded.
    """
    try:
        with Image.open(path) as image:
            image.draft("RGB", (side * 3, side * 3))
            image = ImageOps.exif_transpose(image).convert("RGB")
            width, height = image.size
            crop = min(width, height)
            left, top = (width - crop) // 2, (height - crop) // 2
            image = image.crop((left, top, left + crop, top + crop)).resize((side, side), Image.Resampling.LANCZOS)
            buffer = io.BytesIO()
            image.save(buffer, "JPEG", quality=68, optimize=True)
    except Exception as exc:  # A thumbnail is optional; the cluster itself is still reported.
        logging.debug("No thumbnail for %s: %s", path, exc)
        return None
    return "data:image/jpeg;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")


def _spread(items: list[str], count: int) -> list[str]:
    """Pick evenly spaced items, keeping order.

    Args:
        items: Source list.
        count: Maximum number of items.

    Returns:
        At most count items.
    """
    if count <= 0:
        return []
    if len(items) <= count or count == 1:
        return list(items[:count]) if count == 1 else list(items)
    return [items[round(i * (len(items) - 1) / (count - 1))] for i in range(count)]


PLACE_KM = 50.0


def _letter(index: int) -> str:
    """Label places A, B, ... Z, AA, AB and so on.

    Args:
        index: One-based place index.

    Returns:
        Letter label.
    """
    label = ""
    while index:
        index, rem = divmod(index - 1, 26)
        label = chr(65 + rem) + label
    return label


def _km(a: dict[str, Any], b: dict[str, Any]) -> float:
    """Great-circle distance between two cluster centers.

    Args:
        a: First cluster.
        b: Second cluster.

    Returns:
        Distance in kilometers.
    """
    lat1, lon1 = a["centroid"]["lat"], a["centroid"]["lon"]
    lat2, lon2 = b["centroid"]["lat"], b["centroid"]["lon"]
    h = math.sin(math.radians(lat2 - lat1) / 2) ** 2
    h += math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(math.radians(lon2 - lon1) / 2) ** 2
    return 2 * 6371.0088 * math.asin(min(1.0, math.sqrt(h)))


def _inset(letter: str, group: list[dict[str, Any]]) -> str:
    """Draw a zoomed map of the clusters inside one place, with tappable numbered markers.

    Nearby markers are pushed apart so each number stays readable and tappable.

    Args:
        letter: Place label.
        group: Clusters in the place.

    Returns:
        An HTML figure.
    """
    width, height, pad = 100.0, 70.0, 11.0
    lats = [c["centroid"]["lat"] for c in group]
    lons = [c["centroid"]["lon"] for c in group]
    mid_lat = (min(lats) + max(lats)) / 2
    mid_lon = (min(lons) + max(lons)) / 2
    kx = max(0.05, math.cos(math.radians(mid_lat)))
    scale = max((max(lons) - min(lons)) * kx / (width - 2 * pad), (max(lats) - min(lats)) / (height - 2 * pad)) or 1e-6
    pts = []
    for c in sorted(group, key=lambda c: c["id"]):
        pts.append(
            [
                c,
                width / 2 + (c["centroid"]["lon"] - mid_lon) * kx / scale,
                height / 2 - (c["centroid"]["lat"] - mid_lat) / scale,
            ]
        )
    gap = 9.5
    for _ in range(200):
        moved = False
        for i in range(len(pts)):
            for j in range(i + 1, len(pts)):
                dx, dy = pts[j][1] - pts[i][1], pts[j][2] - pts[i][2]
                dist = math.hypot(dx, dy)
                if dist < gap:
                    if dist < 1e-6:
                        dx, dy, dist = 1.0, 0.0, 1.0
                    push = (gap - dist) / 2
                    ux, uy = dx / dist, dy / dist
                    pts[i][1] -= ux * push
                    pts[i][2] -= uy * push
                    pts[j][1] += ux * push
                    pts[j][2] += uy * push
                    moved = True
        for p in pts:
            p[1] = min(max(p[1], 6.0), width - 6.0)
            p[2] = min(max(p[2], 6.0), height - 9.0)
        if not moved:
            break
    marks = []
    for c, x, y in pts:
        color = PALETTE[(c["id"] - 1) % len(PALETTE)]
        marks.append(
            f'<a href="#c{c["id"]}"><circle cx="{x:.2f}" cy="{y:.2f}" r="4.4" fill="{color}" stroke="white"'
            f' stroke-width="0.8"/><circle cx="{x:.2f}" cy="{y:.2f}" r="6.5" fill="transparent"/>'
            f'<text class="num" x="{x:.2f}" y="{y:.2f}" style="font-size:4px">{c["id"]}</text>'
            f'<title>Cluster {c["id"]}: {c["centroid"]["lat"]:.5f}, {c["centroid"]["lon"]:.5f}</title></a>'
        )
    extent_km = scale * 111.195 * (width - 2 * pad)
    extent = f"{extent_km:.1f} km" if extent_km >= 1 else f"{extent_km * 1000:.0f} m"
    svg = (
        f'<svg viewBox="0 0 {width:g} {height:g}" role="img" aria-label="Place {letter} detail">'
        f'<rect width="{width:g}" height="{height:g}" fill="#eef5f6"/>'
        + "".join(marks)
        + f'<text class="lbl" x="{width - 4:g}" y="7" text-anchor="end" style="font-weight:700">N</text></svg>'
    )
    return (
        f'<figure class="inset"><figcaption><b>{letter}</b> &middot; {len(group)} clusters &middot; '
        f"about {extent} across. Nearby markers are spread apart so each stays tappable.</figcaption>"
        f'<div class="panel">{svg}</div></figure>'
    )


def _separate(
    points: list[list[float]], gap: float, bounds: tuple[float, float, float, float], rounds: int = 200
) -> None:
    """Push overlapping points apart in place, keeping them inside bounds.

    Args:
        points: Mutable [x, y] pairs.
        gap: Minimum distance between point centers.
        bounds: Allowed (min x, max x, min y, max y).
        rounds: Maximum relaxation iterations.
    """
    for _ in range(rounds):
        moved = False
        for i in range(len(points)):
            for j in range(i + 1, len(points)):
                dx, dy = points[j][0] - points[i][0], points[j][1] - points[i][1]
                dist = math.hypot(dx, dy)
                if dist < gap:
                    if dist < 1e-6:
                        dx, dy, dist = 1.0, 0.0, 1.0
                    push = (gap - dist) / 2
                    ux, uy = dx / dist, dy / dist
                    points[i][0] -= ux * push
                    points[i][1] -= uy * push
                    points[j][0] += ux * push
                    points[j][1] += uy * push
                    moved = True
        for p in points:
            p[0] = min(max(p[0], bounds[0]), bounds[1])
            p[1] = min(max(p[1], bounds[2]), bounds[3])
        if not moved:
            break


def _html(
    report: dict[str, Any],
    folder: Path | None = None,
    thumbnails: int = 4,
    credit: str = "",
) -> str:
    """Render clusters as a phone-friendly page with a timeline, a map and thumbnail cards.

    Args:
        report: Output of cluster_photos.
        folder: Photo folder, used to embed thumbnails. None skips thumbnails.
        thumbnails: Maximum thumbnails per cluster.
        credit: Optional photo credit shown in the footer.

    Returns:
        A standalone HTML document with no external resources.
    """
    totals = report["totals"]
    params = report["params"]
    reasons = Counter(item["reason"] for item in report["unplaced"])
    reason_text = ", ".join(f"{count} {reason.replace('_', ' ')}" for reason, count in sorted(reasons.items()))
    clusters = report["clusters"]
    style = """<style>
:root {color-scheme:light}
* {box-sizing:border-box}
body {font:16px/1.45 -apple-system,system-ui,sans-serif;color:#173645;max-width:920px;margin:0 auto;
  padding:16px 14px 40px;
  -webkit-text-size-adjust:100%}
h1 {font-size:26px;margin:8px 0 4px}
h2 {font-size:19px;margin:26px 0 6px}
p {margin:4px 0}
.muted {color:#4f6b75;font-size:14px}
.stats {display:flex;gap:8px;flex-wrap:wrap;margin:12px 0}
.stat {flex:1 1 90px;background:#eef5f6;border-radius:12px;padding:10px 12px}
.stat b {display:block;font-size:24px}
.stat span {font-size:13px;color:#4f6b75}
.panel {background:#f6fafa;border-radius:12px;padding:6px;overflow:hidden}
svg {display:block;width:100%;height:auto}
svg text {font-family:-apple-system,system-ui,sans-serif}
.chips {display:flex;gap:8px;overflow-x:auto;padding:8px 0 4px;-webkit-overflow-scrolling:touch}
.chip {flex:0 0 auto;display:flex;align-items:center;gap:6px;min-height:44px;padding:0 14px;border-radius:22px;
  border:1.5px solid #b9ced1;background:white;color:#173645;text-decoration:none;font-weight:600}
.dot {width:12px;height:12px;border-radius:50%;display:inline-block;flex:0 0 auto}
.card {display:block;background:white;border:1px solid #d5e2e4;border-radius:14px;padding:12px;margin:12px 0;
  scroll-margin-top:12px}
.card:target {border-color:#007a78;box-shadow:0 0 0 3px #bfe0df}
.card h3 {margin:0;font-size:18px;display:flex;align-items:center;gap:8px}
.card .meta {color:#3d5a66;font-size:14px;margin-top:2px}
.thumbs {display:grid;grid-template-columns:repeat(4,1fr);gap:6px;margin-top:10px}
.thumbs img {width:100%;aspect-ratio:1;object-fit:cover;border-radius:8px;background:#eef5f6;display:block}
.more {font-size:13px;color:#4f6b75;margin-top:4px}
details {margin-top:8px}
summary {min-height:44px;display:flex;align-items:center;color:#007a78;font-weight:600;cursor:pointer}
details ol {margin:4px 0 0;padding-left:22px;font-size:13px;word-break:break-all;color:#3d5a66}
.lbl {font-size:3.6px;fill:#4f6b75}
.num {font-weight:700;fill:white;text-anchor:middle;dominant-baseline:central}
.tl {background:#f6fafa;border-radius:12px;padding:4px 10px 8px}
.tl-day {font-weight:700;font-size:15px;margin:12px 0 2px;display:flex;justify-content:space-between;gap:8px}
.tl-range {font-weight:500;color:#4f6b75;font-size:13px}
.tl-row {display:grid;grid-template-columns:34px 1fr 104px;align-items:center;gap:10px;min-height:46px;
  text-decoration:none;color:#173645;border-bottom:1px solid #e3eeef}
.tl-id {width:30px;height:30px;border-radius:50%;color:white;font-weight:700;font-size:14px;display:flex;
  align-items:center;justify-content:center}
.tl-track {position:relative;height:12px;background:#e3eeef;border-radius:6px;display:block}
.tl-bar {position:absolute;top:0;bottom:0;border-radius:6px;min-width:8px}
.tl-info {font-size:13px;text-align:right;line-height:1.25;white-space:nowrap}
.tl-info small {display:block;color:#4f6b75;font-size:12px}
.inset {margin:12px 0 0}
.inset figcaption {font-size:14px;margin:0 0 6px;color:#3d5a66}
.legend {list-style:none;padding:0;margin:10px 0 0;font-size:14px;color:#3d5a66}
.legend li {padding:4px 0}
.legend b {display:inline-block;min-width:22px;height:22px;border-radius:11px;background:#173645;color:white;
  text-align:center;line-height:22px;font-size:12px;margin-right:4px}
footer {margin-top:28px;font-size:13px;color:#4f6b75}
</style>"""
    head = f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1, viewport-fit=cover">
<title>Photo clusters</title>
{style}</head><body>
<h1>Photo clusters</h1>
<p class="muted">Photos grouped by capture time and GPS location. Tap a cluster in the timeline, the map or the
list to jump to its card.</p>
<div class="stats">
<div class="stat"><b>{totals['clusters']}</b><span>clusters</span></div>
<div class="stat"><b>{totals['clustered']}</b><span>photos grouped</span></div>
<div class="stat"><b>{totals['unplaced']}</b><span>unplaced</span></div>
<div class="stat"><b>{totals['images']}</b><span>images scanned</span></div>
</div>
<p class="muted">Settings: gap up to {_esc(_duration(params['max_time_gap_seconds']))} between consecutive photos,
within {params['gps_radius_meters']:g} m of the cluster center, at least {params['min_count']} photos
per cluster.</p>"""
    footer = "<footer>" + (f"{_esc(credit)}<br>" if credit else "") + "</footer></body></html>"
    if reasons:
        head += f'<p class="muted">Unplaced: {_esc(reason_text)}.</p>'
    if not clusters:
        return head + "<p>No clusters met the criteria.</p>" + footer

    first = min(datetime.fromisoformat(c["start"]) for c in clusters)
    last = max(datetime.fromisoformat(c["end"]) for c in clusters)

    # Timeline: one row per cluster, grouped under its UTC day, bars scaled to that day's clusters.
    rows = []
    by_day: dict[Any, list[dict[str, Any]]] = {}
    for c in clusters:
        by_day.setdefault(datetime.fromisoformat(c["start"]).date(), []).append(c)
    for day, members in by_day.items():
        day_start = min(datetime.fromisoformat(c["start"]) for c in members)
        day_end = max(datetime.fromisoformat(c["end"]) for c in members)
        day_span = (day_end - day_start).total_seconds()
        rows.append(
            f'<div class="tl-day">{day:%a}, {day:%b} {day.day} {day.year}'
            f'<span class="tl-range">{day_start:%H:%M}&ndash;{day_end:%H:%M} UTC</span></div>'
        )
        for c in members:
            start_dt = datetime.fromisoformat(c["start"])
            end_dt = datetime.fromisoformat(c["end"])
            left = 100 * (start_dt - day_start).total_seconds() / day_span if day_span else 0.0
            width = 100 * (end_dt - start_dt).total_seconds() / day_span if day_span else 100.0
            width = max(width, 3.0)
            left = min(left, 100 - width)
            color = PALETTE[(c["id"] - 1) % len(PALETTE)]
            rows.append(
                f'<a class="tl-row" href="#c{c["id"]}"><span class="tl-id" style="background:{color}">{c["id"]}</span>'
                f'<span class="tl-track"><span class="tl-bar"'
                f' style="left:{left:.1f}%;width:{width:.1f}%;background:{color}">'
                f'</span></span><span class="tl-info">{start_dt:%H:%M}&ndash;{end_dt:%H:%M}'
                f'<small>{c["count"]} photos, {_duration(c["duration_seconds"])}</small></span></a>'
            )
    timeline = '<div class="tl">' + "".join(rows) + "</div>"

    # Places: single-linkage groups of clusters whose centers are within PLACE_KM of each other.
    places: list[list[dict[str, Any]]] = []
    for c in clusters:
        near = [g for g in places if any(_km(c, o) <= PLACE_KM for o in g)]
        if not near:
            places.append([c])
            continue
        merged = [c]
        for g in near:
            merged += g
            places.remove(g)
        places.append(merged)
    places.sort(key=lambda g: min(c["id"] for c in g))

    def place_center(group: list[dict[str, Any]]) -> tuple[float, float]:
        """Average center of a place, weighted by photo count.

        Args:
            group: Clusters in the place.

        Returns:
            Latitude and longitude.
        """
        weight = sum(c["count"] for c in group)
        return (
            sum(c["centroid"]["lat"] * c["count"] for c in group) / weight,
            sum(c["centroid"]["lon"] * c["count"] for c in group) / weight,
        )

    centers = [place_center(g) for g in places]
    plats = [p[0] for p in centers]
    plons = [p[1] for p in centers]
    mid_lat = (min(plats) + max(plats)) / 2
    mid_lon = (min(plons) + max(plons)) / 2
    kx = max(0.05, math.cos(math.radians(mid_lat)))
    map_w, map_h, pad = 100.0, 66.0, 14.0
    scale = max((max(plons) - min(plons)) * kx / (map_w - 2 * pad), (max(plats) - min(plats)) / (map_h - 2 * pad))
    markers, insets, legend = [], [], []
    positions = []
    for plat, plon in centers:
        if len(places) == 1:
            positions.append([map_w / 2, map_h / 2])
        else:
            positions.append([map_w / 2 + (plon - mid_lon) * kx / scale, map_h / 2 - (plat - mid_lat) / scale])
    _separate(positions, 11.0, (6.0, map_w - 6.0, 6.0, map_h - 9.0))
    for k, (group, (plat, plon), (x, y)) in enumerate(zip(places, centers, positions), start=1):
        letter = _letter(k)
        ids = ", ".join(str(c["id"]) for c in sorted(group, key=lambda c: c["id"]))
        photos = sum(c["count"] for c in group)
        markers.append(
            f'<g><circle cx="{x:.2f}" cy="{y:.2f}" r="5" fill="#173645" stroke="white" stroke-width="0.9"/>'
            f'<text class="num" x="{x:.2f}" y="{y:.2f}" style="font-size:4.6px">{letter}</text>'
            f"<title>Place {letter}: clusters {ids}</title></g>"
        )
        legend.append(
            f"<li><b>{letter}</b> {plat:.3f}, {plon:.3f} &middot; clusters {_esc(ids)} &middot; {photos} photos</li>"
        )
        if len(group) > 1:
            insets.append(_inset(letter, group))
    if len(places) == 1:
        scale_bar = ""
    else:
        km_per_unit = scale * 111.195
        target_km = km_per_unit * 20.0
        nice = min(
            (1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000),
            key=lambda v: abs(math.log(v / max(target_km, 1e-9))),
        )
        bar_units = min(nice / km_per_unit, 60)
        scale_bar = (
            f'<path d="M5 {map_h - 6:g}v2h{bar_units:.2f}v-2" fill="none" stroke="#173645" stroke-width="0.6"/>'
            f'<text class="lbl" x="{5 + bar_units / 2:.2f}" y="{map_h - 5:g}" text-anchor="middle">{nice:g} km</text>'
        )
    overview = (
        f'<svg viewBox="0 0 {map_w:g} {map_h:g}" role="img" aria-label="Overview map of places">'
        f'<rect width="{map_w:g}" height="{map_h:g}" fill="#eef5f6"/>'
        + "".join(markers)
        + scale_bar
        + f'<text class="lbl" x="{map_w - 4:g}" y="7" text-anchor="end" style="font-weight:700">N</text>'
        f'<path d="M{map_w - 5.2:g} 12V8.5m-1.2 1.2 1.2-1.4 1.2 1.4" fill="none" stroke="#4f6b75"'
        f' stroke-width="0.5"/></svg>'
    )
    map_svg = overview + "</div>" + "".join(insets) + '<ul class="legend">' + "".join(legend) + "</ul>"

    chips = "".join(
        f'<a class="chip" href="#c{c["id"]}"><i class="dot" style="background:{PALETTE[(c["id"] - 1) % len(PALETTE)]}">'
        f'</i>#{c["id"]} &middot; {c["count"]}</a>'
        for c in clusters
    )

    cards = []
    for c in clusters:
        color = PALETTE[(c["id"] - 1) % len(PALETTE)]
        start_dt = datetime.fromisoformat(c["start"])
        end_dt = datetime.fromisoformat(c["end"])
        thumbs = []
        if folder is not None and thumbnails > 0:
            for name in _spread(c["images"], thumbnails):
                uri = _thumbnail(folder / name)
                if uri:
                    thumbs.append(f'<img src="{uri}" alt="" loading="lazy" decoding="async">')
        shown = len(thumbs)
        more = f'<div class="more">{shown} of {c["count"]} photos shown</div>' if shown and shown < c["count"] else ""
        names = "".join(f"<li>{_esc(name)}</li>" for name in c["images"])
        cards.append(
            f'<section class="card" id="c{c["id"]}"><h3><i class="dot" style="background:{color}"></i>Cluster {c["id"]}'
            f'<span class="muted">&middot; {c["count"]} photos</span></h3>'
            f'<div class="meta">{start_dt:%a}, {start_dt:%b} {start_dt.day} {start_dt.year} &middot; '
            f"{start_dt:%H:%M}&ndash;{end_dt:%H:%M} UTC &middot; {_duration(c['duration_seconds'])}</div>"
            f'<div class="meta">{c["centroid"]["lat"]:.5f}, {c["centroid"]["lon"]:.5f}</div>'
            + (f'<div class="thumbs">{"".join(thumbs)}</div>{more}' if thumbs else "")
            + f"<details><summary>Show file names</summary><ol>{names}</ol></details></section>"
        )

    return (
        head
        + f'<div class="chips">{chips}</div>'
        + f'<h2>Timeline</h2><p class="muted">{first:%b} {first.day}, {first.year} to {last:%b} {last.day}, {last.year}'
        " (UTC). Bars are scaled within each day.</p>"
        + timeline
        + '<h2>Map</h2><p class="muted">Places are groups of clusters within about 50 km. North is up.</p>'
        '<div class="panel">' + map_svg + "<h2>Clusters</h2>" + "".join(cards) + footer
    )


def _summary(report: dict[str, Any], folder: Path) -> str:
    """Summarize totals, skipped-file reasons and ignored file types.

    Args:
        report: Output of cluster_photos.
        folder: Scanned photo folder.

    Returns:
        A short multi-line summary.
    """
    totals = report["totals"]
    reasons = Counter(item["reason"] for item in report["unplaced"])
    ignored = Counter(
        path.suffix.lower() or "(no extension)"
        for path in folder.rglob("*")
        if path.is_file() and path.suffix.lower() not in IMAGE_SUFFIXES
    )
    lines = [
        f"{totals['images']} images scanned: {totals['clustered']} grouped into {totals['clusters']} clusters, "
        f"{totals['unplaced']} unplaced"
    ]
    if reasons:
        lines.append("Unplaced by reason: " + ", ".join(f"{r} {n}" for r, n in sorted(reasons.items())))
    if ignored:
        lines.append(
            f"Ignored {sum(ignored.values())} files of other types: "
            + ", ".join(f"{suffix} {n}" for suffix, n in sorted(ignored.items()))
        )
    return chr(10).join(lines)


def main() -> None:
    """Parse clustering limits and write both reports to the output directory."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("."), help="Report directory")
    parser.add_argument("--max-time-gap", type=_seconds, default=1800, help="Seconds or a duration such as 30m")
    parser.add_argument("--gps-radius", type=float, default=100, help="Centroid radius in meters")
    parser.add_argument("--min-count", type=int, default=2, help="Minimum photos per cluster")
    parser.add_argument(
        "--thumbnails", type=int, default=4, help="Maximum embedded thumbnails per cluster, 0 to disable"
    )
    parser.add_argument("--credit", default="", help="Photo credit line shown at the bottom of clusters.html")
    args = parser.parse_args()
    try:
        report = cluster_photos(args.folder, args.max_time_gap, args.gps_radius, args.min_count)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        (args.output_dir / "clusters.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        if args.thumbnails < 0:
            raise ValueError("--thumbnails must be nonnegative")
        page = _html(report, args.folder, args.thumbnails, args.credit)
        (args.output_dir / "clusters.html").write_text(page, encoding="utf-8")
        print(_summary(report, args.folder))
        print(f"Wrote {args.output_dir / 'clusters.json'} and {args.output_dir / 'clusters.html'}")
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
