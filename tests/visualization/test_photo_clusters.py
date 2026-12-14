"""CPU-only tests for the standalone photo reports."""

import json
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image
from PIL.TiffImagePlugin import IFDRational

from visualization.photo_clusters import cluster_photos

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "cluster_photos.py"


def _photo(
    path: Path,
    time: str | None = "12:00:00",
    seconds: int | None = 0,
    refs: str = "NW",
    offset: str = "",
    fraction: str = "",
) -> None:
    """Write a small image with optional nested EXIF directories.

    Args:
        path: Image destination.
        time: Original time of day or None to omit.
        seconds: Latitude arcseconds or None to omit GPS.
        refs: Latitude and longitude hemispheres.
        offset: Optional UTC offset.
        fraction: Optional fractional digits.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    exif = Image.Exif()
    if time:
        tags = {36867: f"2025:01:02 {time}"}
        if offset:
            tags[36881] = offset
        if fraction:
            tags[37521] = fraction
        exif[34665] = tags
    if seconds is not None:
        exif[34853] = {
            1: refs[0],
            2: (IFDRational(37), IFDRational(30), IFDRational(seconds)),
            3: refs[1],
            4: (IFDRational(122), IFDRational(15), IFDRational(3, 2)),
        }
    Image.new("RGB", (4, 4)).save(path, exif=exif)


@pytest.mark.parametrize("refs,sign", [("NW", 1), ("SE", -1)])
def test_exif(tmp_path: Path, refs: str, sign: int) -> None:
    """Check signed rational GPS and UTC conversion with fractional seconds.

    Args:
        tmp_path: Temporary photo directory.
        refs: Hemisphere pair.
        sign: Expected latitude sign.
    """
    _photo(tmp_path / "a.jpg", seconds=9, refs=refs, offset="-07:30", fraction="0123")
    (cluster,) = cluster_photos(tmp_path, min_count=1)["clusters"]
    assert cluster["start"] == "2025-01-02T19:30:00.012300+00:00"
    assert cluster["centroid"] == pytest.approx({"lat": sign * 37.5025, "lon": -sign * (122.25 + 1.5 / 3600)})


def test_time_chain(tmp_path: Path) -> None:
    """Apply inclusive gaps to consecutive capture times across offsets.

    Args:
        tmp_path: Temporary photo directory.
    """
    _photo(tmp_path / "a.jpg", "13:00:00", offset="+01:00")
    _photo(tmp_path / "b.jpg", "12:00:10")
    _photo(tmp_path / "c.jpg", "12:00:20")
    _photo(tmp_path / "d.jpg", "12:00:30", fraction="01")
    report = cluster_photos(tmp_path, max_time_gap=10, gps_radius=0)
    assert report["clusters"][0]["duration_seconds"] == 20
    assert report["unplaced"] == [{"path": "d.jpg", "reason": "below_min_count"}]


def test_centroid_radius(tmp_path: Path) -> None:
    """Split when close neighbors drift beyond the running centroid radius.

    Args:
        tmp_path: Temporary photo directory.
    """
    for i in reversed(range(4)):
        _photo(tmp_path / f"{i}.jpg", seconds=i)
    clusters = cluster_photos(tmp_path, gps_radius=40)["clusters"]
    assert [c["images"] for c in clusters] == [["0.jpg", "1.jpg"], ["2.jpg", "3.jpg"]]
    assert clusters[0]["centroid"]["lat"] == pytest.approx(37.5 + 0.5 / 3600, abs=1e-9)
    assert not cluster_photos(tmp_path, gps_radius=40, min_count=3)["clusters"]


def test_unplaced(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Account for missing tags and warn on unreadable input.

    Args:
        tmp_path: Temporary photo directory.
        caplog: Captured decoder warnings.
    """
    Image.new("RGB", (4, 4)).save(tmp_path / "bare.jpg")
    _photo(tmp_path / "no-gps.jpg", seconds=None)
    _photo(tmp_path / "no-time.jpeg", time=None)
    (tmp_path / "bad.heic").write_bytes(b"unreadable")
    (tmp_path / "ignored.txt").touch()
    report = cluster_photos(tmp_path)
    assert report["totals"]["images"] == 4
    assert "bad.heic" in caplog.text
    assert report["unplaced"] == [
        {"path": "bad.heic", "reason": "unreadable"},
        {"path": "bare.jpg", "reason": "missing_or_invalid_time_and_gps"},
        {"path": "no-gps.jpg", "reason": "missing_or_invalid_gps"},
        {"path": "no-time.jpeg", "reason": "missing_or_invalid_time"},
    ]


def test_cli(tmp_path: Path) -> None:
    """Check the complete schema and repeatability outside the checkout.

    Args:
        tmp_path: Temporary working directory.
    """
    folder = tmp_path / "photos"
    _photo(folder / "trip/b.JPEG", "12:30:00")
    _photo(folder / "a.jpg")
    _photo(folder / "later.png", "14:00:00")
    out = tmp_path / "out"
    command = [
        sys.executable,
        str(SCRIPT),
        "photos",
        "--output-dir",
        "out",
        "--max-time-gap",
        "30m",
        "--gps-radius",
        "80",
        "--min-count",
        "2",
    ]
    subprocess.run(command, cwd=tmp_path, check=True)
    data = (out / "clusters.json").read_bytes()
    html = (out / "clusters.html").read_bytes()
    assert json.loads(data) == {
        "params": {"max_time_gap_seconds": 1800, "gps_radius_meters": 80, "min_count": 2},
        "totals": {"images": 3, "clustered": 2, "unplaced": 1, "clusters": 1},
        "clusters": [
            {
                "id": 1,
                "images": ["a.jpg", "trip/b.JPEG"],
                "count": 2,
                "start": "2025-01-02T12:00:00+00:00",
                "end": "2025-01-02T12:30:00+00:00",
                "duration_seconds": 1800,
                "centroid": {"lat": pytest.approx(37.5), "lon": pytest.approx(-122.250416667)},
            }
        ],
        "unplaced": [{"path": "later.png", "reason": "below_min_count"}],
    }
    assert b"<line " in html and b"<circle " in html and b"http" not in html
    subprocess.run(command, cwd=tmp_path, check=True)
    assert (out / "clusters.json").read_bytes() == data
    assert (out / "clusters.html").read_bytes() == html


def test_empty_report(tmp_path: Path) -> None:
    """Write an offline report even when no photo qualifies.

    Args:
        tmp_path: Empty input and output directory.
    """
    subprocess.run([sys.executable, str(SCRIPT), "."], cwd=tmp_path, check=True)
    assert json.loads((tmp_path / "clusters.json").read_text())["clusters"] == []
    assert "No clusters" in (tmp_path / "clusters.html").read_text()


@pytest.mark.parametrize("gap,radius,count", [(-1, 10, 1), (0, float("nan"), 1), (0, 0, 0)])
def test_invalid_limits(tmp_path: Path, gap: float, radius: float, count: int) -> None:
    """Reject invalid limits before scanning.

    Args:
        tmp_path: Photo directory.
        gap: Time limit in seconds.
        radius: Distance limit in meters.
        count: Minimum run size.
    """
    with pytest.raises(ValueError):
        cluster_photos(tmp_path, gap, radius, count)
