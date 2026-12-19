"""Find time-ordered collections of geotagged photos without opening a Studio workspace.

Sort usable photos by capture time, then relative path. A time with an EXIF offset keeps
that offset and is compared as its UTC instant. A time without one is the camera's local
clock, stays naive and is compared as written; it is never relabeled as UTC. Extend the
current run if the gap from its last photo and the haversine distance to its spherical
centroid are both within the inclusive limits. Otherwise start a new run. Never revisit
closed runs. Report short runs as unplaced alongside unreadable photos and those without
usable capture times or GPS coordinates.
"""

from __future__ import annotations

import logging
import math
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, NamedTuple

from PIL import Image
from PIL.ExifTags import GPS, IFD, Base

try:
    from pillow_heif import register_heif_opener

    register_heif_opener()
    HEIF_SUPPORTED = True
except ImportError:  # HEIC files are then reported as heic_unsupported.
    HEIF_SUPPORTED = False

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".heic", ".heif"}


class Photo(NamedTuple):
    """A relative image path, capture time and position in decimal degrees.

    The time is aware when EXIF records an offset and naive (camera local clock) otherwise.
    """

    path: str
    time: datetime
    lat: float
    lon: float


def _timestamp(tags: dict) -> datetime:
    """Parse the original capture time to microsecond precision.

    Args:
        tags: EXIF fields keyed by numeric tag.

    Returns:
        An aware timestamp in the recorded offset when OffsetTimeOriginal is present, otherwise
        a naive timestamp holding the camera's local clock time.
    """
    date = tags[Base.DateTimeOriginal].strip()
    fraction = tags.get(Base.SubsecTimeOriginal, "").strip() or "0"
    # EXIF fills unknown values with spaces and colons, so "   :  " also means no offset.
    offset = tags.get(Base.OffsetTimeOriginal, "").strip()
    if not fraction.isdecimal():
        raise ValueError("Invalid fractional seconds")
    if not offset.strip(" :"):
        return datetime.strptime(f"{date}.{fraction[:6]}", "%Y:%m:%d %H:%M:%S.%f")
    # %z also accepts seconds and fractional seconds, which EXIF cannot represent.
    if not re.fullmatch(r"Z|[+-][0-9]{2}:[0-9]{2}", offset):
        raise ValueError("Invalid EXIF offset")
    time = datetime.strptime(f"{date}.{fraction[:6]}{offset}", "%Y:%m:%d %H:%M:%S.%f%z")
    instant(time)  # Reject dates outside the comparison range while still handling this file.
    return time


def instant(time: datetime) -> datetime:
    """Map a capture time to a naive value that can be sorted and subtracted.

    Aware times become their UTC instant; naive camera clock times are used as written.
    This lets a folder mix both kinds without comparing aware and naive datetimes.

    Args:
        time: Aware or naive capture time.

    Returns:
        A naive datetime.
    """
    if time.tzinfo is None:
        return time
    return time.astimezone(timezone.utc).replace(tzinfo=None)


def _degrees(dms: tuple, ref: str, directions: str) -> float:
    """Convert rational degrees, minutes and seconds to signed degrees.

    Args:
        dms: EXIF coordinate components.
        ref: Hemisphere letter.
        directions: Positive and negative hemisphere letters.

    Returns:
        The signed coordinate.
    """
    parts = [float(value) for value in dms]
    if len(parts) == 2:  # Some cameras omit the seconds component.
        parts.append(0.0)
    degrees, minutes, seconds = parts
    if ref not in tuple(directions) or not (degrees >= 0 and 0 <= minutes < 60 and 0 <= seconds < 60):
        raise ValueError("Invalid GPS coordinate")
    value = degrees + minutes / 60 + seconds / 3600
    if value > (90 if directions == "NS" else 180):
        raise ValueError("GPS coordinate out of range")
    return value if ref == directions[0] else -value


def _read_photo(path: Path, name: str) -> Photo | str:
    """Read metadata without decoding image pixels.

    Args:
        path: File to open.
        name: Folder-relative path.

    Returns:
        A photo or a reason for leaving it unplaced.
    """
    if path.suffix.lower() in {".heic", ".heif"} and not HEIF_SUPPORTED:
        return "heic_unsupported"
    with Image.open(path) as image:
        exif = image.getexif()
        tags = dict(exif)
        tags.update(exif.get_ifd(IFD.Exif))
        gps = exif.get_ifd(IFD.GPSInfo)
    try:
        time = _timestamp(tags)
    except (KeyError, ValueError, TypeError, AttributeError, OverflowError):
        time = None
    try:
        lat = _degrees(gps[GPS.GPSLatitude], gps[GPS.GPSLatitudeRef], "NS")
        lon = _degrees(gps[GPS.GPSLongitude], gps[GPS.GPSLongitudeRef], "EW")
    except (KeyError, ValueError, TypeError, ArithmeticError):
        return "missing_or_invalid_time_and_gps" if time is None else "missing_or_invalid_gps"
    if time is None:
        return "missing_or_invalid_time"
    return Photo(name, time, lat, lon)


def _distance(lat: float, lon: float, photo: Photo) -> float:
    """Compute great-circle distance using the haversine formula.

    Args:
        lat: Centroid latitude in degrees.
        lon: Centroid longitude in degrees.
        photo: Next candidate.

    Returns:
        Distance in meters.
    """
    a = math.sin(math.radians(photo.lat - lat) / 2) ** 2
    a += (
        math.cos(math.radians(lat))
        * math.cos(math.radians(photo.lat))
        * math.sin(math.radians(photo.lon - lon) / 2) ** 2
    )
    return 2 * 6371008.8 * math.asin(min(1.0, math.sqrt(a)))


def cluster_photos(
    folder: Path, max_time_gap: float = 1800, gps_radius: float = 100, min_count: int = 2
) -> dict[str, Any]:
    """Scan a folder recursively and summarize its dense photo collections.

    Args:
        folder: Root for relative image paths.
        max_time_gap: Maximum consecutive gap in seconds.
        gps_radius: Maximum distance to the current centroid in meters.
        min_count: Minimum retained run size.

    Returns:
        JSON-ready parameters, totals, clusters and unplaced paths with reasons.
    """
    if not folder.is_dir():
        raise NotADirectoryError(f"Not a photo directory: {folder}")
    if not all(math.isfinite(v) and v >= 0 for v in (max_time_gap, gps_radius)) or min_count < 1:
        raise ValueError("Gap and radius must be finite and nonnegative, and minimum count must be positive")
    photos = []
    unplaced = []
    for path in sorted(folder.rglob("*")):
        if path.suffix.lower() not in IMAGE_SUFFIXES or not path.is_file() or path.name.startswith("."):
            continue
        name = path.relative_to(folder).as_posix()
        try:
            result = _read_photo(path, name)
        except Exception as exc:
            # Decoders can raise format-specific exceptions for corrupt or unsupported files.
            logging.warning("Skipping %s: %s", name, exc)
            result = "unreadable"
        if isinstance(result, Photo):
            photos.append(result)
        else:
            unplaced.append({"path": name, "reason": result})

    clusters = []
    run: list[Photo] = []
    lat = lon = x = y = z = 0.0

    def finish() -> None:
        """Record the current run using its final centroid."""
        if len(run) < min_count:
            unplaced.extend({"path": p.path, "reason": "below_min_count"} for p in run)
            return
        start, end = run[0].time, run[-1].time
        clusters.append(
            {
                "id": len(clusters) + 1,
                "images": [p.path for p in run],
                "start": start.isoformat(),
                "end": end.isoformat(),
                "duration_seconds": (instant(end) - instant(start)).total_seconds(),
                "centroid": {"lat": lat, "lon": lon},
                "count": len(run),
            }
        )

    for photo in sorted(photos, key=lambda p: (instant(p.time), p.path)):
        if run and (
            (instant(photo.time) - instant(run[-1].time)).total_seconds() > max_time_gap
            or _distance(lat, lon, photo) > gps_radius
        ):
            finish()
            run.clear()
            x = y = z = 0.0
        run.append(photo)
        # Sum unit vectors so a run crossing the antimeridian stays near 180 degrees.
        phi, lam = math.radians(photo.lat), math.radians(photo.lon)
        x += math.cos(phi) * math.cos(lam)
        y += math.cos(phi) * math.sin(lam)
        z += math.sin(phi)
        if len(run) == 1:
            lat, lon = photo.lat, photo.lon
        elif (lat, lon) != (photo.lat, photo.lon) and math.hypot(x, y, z) > 1e-12:
            lat = math.degrees(math.atan2(z, math.hypot(x, y)))
            lon = math.degrees(math.atan2(y, x))
    if run:
        finish()

    placed = sum(c["count"] for c in clusters)
    return {
        "params": {"max_time_gap_seconds": max_time_gap, "gps_radius_meters": gps_radius, "min_count": min_count},
        "totals": {
            "images": placed + len(unplaced),
            "clustered": placed,
            "unplaced": len(unplaced),
            "clusters": len(clusters),
        },
        "clusters": clusters,
        "unplaced": sorted(unplaced, key=lambda item: item["path"]),
    }
