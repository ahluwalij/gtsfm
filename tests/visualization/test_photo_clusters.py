"""CPU-only tests for the standalone photo reports."""

import base64
import io
import json
import math
import re
import shutil
import subprocess
import sys
from html.parser import HTMLParser
from pathlib import Path

import numpy as np
import pytest
from PIL import Image
from PIL.TiffImagePlugin import IFDRational

import thirdparty.colmap.scripts.python.read_write_model as colmap_io
from visualization.photo_clusters import cluster_photos

SCRIPTS = Path(__file__).resolve().parents[2] / "scripts"
SCRIPT = SCRIPTS / "cluster_photos.py"
EXPORT_SCRIPT = SCRIPTS / "export_cluster_3d.py"
sys.path.insert(0, str(SCRIPTS))

import cluster_photos as report_cli
import export_cluster_3d as exporter


def _photo(
    path: Path,
    time: str | None = "12:00:00",
    seconds: int | None = 0,
    refs: str = "NW",
    offset: str = "",
    fraction: str = "",
    date: str = "2025:01:02",
) -> None:
    """Write a small image with optional nested EXIF directories.

    Args:
        path: Image destination.
        time: Original time of day or None to omit.
        seconds: Latitude arcseconds or None to omit GPS.
        refs: Latitude and longitude hemispheres.
        offset: Optional UTC offset.
        fraction: Optional fractional digits.
        date: Original EXIF calendar date.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    exif = Image.Exif()
    if time:
        tags = {36867: f"{date} {time}"}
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
    """Check signed rational GPS and a preserved UTC offset with fractional seconds.

    Args:
        tmp_path: Temporary photo directory.
        refs: Hemisphere pair.
        sign: Expected latitude sign.
    """
    _photo(tmp_path / "a.jpg", seconds=9, refs=refs, offset="-07:30", fraction="0123")
    (cluster,) = cluster_photos(tmp_path, min_count=1)["clusters"]
    assert cluster["start"] == "2025-01-02T12:00:00.012300-07:30"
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
                "start": "2025-01-02T12:00:00",
                "end": "2025-01-02T12:30:00",
                "duration_seconds": 1800,
                "centroid": {"lat": pytest.approx(37.5), "lon": pytest.approx(-122.250416667)},
            }
        ],
        "unplaced": [{"path": "later.png", "reason": "below_min_count"}],
    }
    assert b'class="tl-row"' in html and b"<circle " in html and b"http" not in html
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


def test_real_world_edge_cases(tmp_path: Path) -> None:
    """Skip dot-files, accept GPS without seconds and read HEIC when a decoder is installed.

    Args:
        tmp_path: Temporary photo directory.
    """
    _photo(tmp_path / "a.jpg", "12:00:00")
    _photo(tmp_path / "b.jpg", "12:05:00")
    (tmp_path / "._a.jpg").write_bytes(b"macOS resource fork")
    (tmp_path / "notes.txt").write_text("not an image")
    report = cluster_photos(tmp_path)
    assert report["totals"] == {"images": 2, "clustered": 2, "unplaced": 0, "clusters": 1}

    two = tmp_path / "two"
    two.mkdir()
    for name in ("c.jpg", "d.jpg"):
        exif = Image.Exif()
        exif[34665] = {36867: "2025:01:02 12:00:00"}
        exif[34853] = {1: "N", 2: (IFDRational(37), IFDRational(30)), 3: "W", 4: (IFDRational(122), IFDRational(15))}
        Image.new("RGB", (4, 4)).save(two / name, exif=exif)
    (cluster,) = cluster_photos(two)["clusters"]
    assert cluster["centroid"] == pytest.approx({"lat": 37.5, "lon": -122.25})

    pillow_heif = pytest.importorskip("pillow_heif")
    pillow_heif.register_heif_opener()
    heic = tmp_path / "heic"
    heic.mkdir()
    for i, name in enumerate(("e.heic", "f.HEIF")):
        exif = Image.Exif()
        exif[34665] = {36867: f"2025:01:02 12:0{i}:00"}
        exif[34853] = {
            1: "N",
            2: (IFDRational(37), IFDRational(30), IFDRational(0)),
            3: "W",
            4: (IFDRational(122), IFDRational(15), IFDRational(0)),
        }
        Image.new("RGB", (8, 8)).save(heic / name, exif=exif)
    assert cluster_photos(heic)["totals"]["clustered"] == 2


def test_phone_report(tmp_path: Path) -> None:
    """Write a responsive offline page with embedded thumbnails and escaped file names.

    Args:
        tmp_path: Temporary working directory.
    """
    folder = tmp_path / "photos"
    _photo(folder / "a.jpg")
    _photo(folder / "b & <c>.jpg", "12:10:00")
    _photo(folder / "later.png", "14:00:00")
    out = tmp_path / "out"
    command = [sys.executable, str(SCRIPT), "photos", "--output-dir", "out", "--credit", "Credit <line>"]
    result = subprocess.run(command, cwd=tmp_path, check=True, capture_output=True, text=True)
    assert "3 images scanned: 2 grouped into 1 clusters, 1 unplaced" in result.stdout
    assert "Unplaced by reason: below_min_count 1" in result.stdout
    page = (out / "clusters.html").read_text()
    assert '<meta name="viewport" content="width=device-width' in page
    assert page.count("data:image/jpeg;base64,") == 2
    assert "http" not in page and "<script" not in page
    assert "b &amp; &lt;c&gt;.jpg" in page and "b & <c>.jpg" not in page
    assert "Credit &lt;line&gt;" in page
    assert 'href="#c1"' in page and 'id="c1"' in page
    subprocess.run(command + ["--thumbnails", "0"], cwd=tmp_path, check=True, capture_output=True)
    assert "data:image" not in (out / "clusters.html").read_text()


def test_rotated_thumbnail(tmp_path: Path) -> None:
    """Apply the EXIF orientation before cropping a thumbnail.

    Args:
        tmp_path: Temporary photo directory.
    """
    from cluster_photos import _thumbnail

    exif = Image.Exif()
    exif[274] = 6
    Image.new("RGB", (40, 20), (200, 0, 0)).save(tmp_path / "r.jpg", exif=exif)
    uri = _thumbnail(tmp_path / "r.jpg", side=16)
    assert uri is not None and uri.startswith("data:image/jpeg;base64,")
    thumb = Image.open(io.BytesIO(base64.b64decode(uri.split(",", 1)[1])))
    assert thumb.size == (16, 16)
    assert _thumbnail(tmp_path / "missing.jpg") is None


def _page(tmp_path: Path, *extra: str) -> str:
    """Run the report CLI on tmp_path/photos without thumbnails and return clusters.html.

    Thumbnails are off so random base64 text cannot contain the strings under test.

    Args:
        tmp_path: Working directory holding the photos folder.
        extra: Additional command-line arguments.

    Returns:
        The page text.
    """
    command = [sys.executable, str(SCRIPT), "photos", "--output-dir", "out", "--thumbnails", "0", *extra]
    subprocess.run(command, cwd=tmp_path, check=True, capture_output=True)
    return (tmp_path / "out" / "clusters.html").read_text()


def test_naive_local_time(tmp_path: Path) -> None:
    """Keep times without OffsetTimeOriginal as camera local time, never labeled UTC.

    Args:
        tmp_path: Temporary working directory.
    """
    folder = tmp_path / "photos"
    _photo(folder / "a.jpg", "12:00:00")
    _photo(folder / "b.jpg", "12:10:00", offset="   :  ")  # EXIF placeholder for an unknown offset.
    (cluster,) = cluster_photos(folder)["clusters"]
    assert (cluster["start"], cluster["end"]) == ("2025-01-02T12:00:00", "2025-01-02T12:10:00")
    page = _page(tmp_path)
    assert "UTC" not in page and "+00:00" not in page
    assert "Camera local time (EXIF DateTimeOriginal; no timezone offset recorded)." in page
    assert page.count("12:00&ndash;12:10 local") == 2  # Day header and card.


@pytest.mark.parametrize("offset,label", [("-07:30", "UTC-07:30"), ("+05:45", "UTC+05:45"), ("+00:00", "UTC")])
def test_offset_time(tmp_path: Path, offset: str, label: str) -> None:
    """Preserve an explicit OffsetTimeOriginal in JSON and show it in the page.

    Args:
        tmp_path: Temporary working directory.
        offset: Recorded EXIF offset.
        label: Expected zone label.
    """
    folder = tmp_path / "photos"
    _photo(folder / "a.jpg", "12:00:00", offset=offset)
    _photo(folder / "b.jpg", "12:10:00", offset=offset)
    (cluster,) = cluster_photos(folder)["clusters"]
    assert cluster["start"] == f"2025-01-02T12:00:00{offset}"
    page = _page(tmp_path)
    assert page.count(f"12:00&ndash;12:10 {label}") == 2  # Day header and card.
    assert f"Times in {label} (EXIF OffsetTimeOriginal)." in page
    assert " local" not in page and page.count("UTC") == 3


def test_mixed_time_kinds(tmp_path: Path) -> None:
    """Order and chain aware times by UTC instant and naive times by wall clock in one folder.

    Args:
        tmp_path: Temporary working directory.
    """
    folder = tmp_path / "photos"
    _photo(folder / "a.jpg", "12:00:00")
    _photo(folder / "b.jpg", "11:00:05", offset="-01:00")  # 12:00:05 UTC.
    _photo(folder / "c.jpg", "13:00:10", offset="+01:00")  # 12:00:10 UTC.
    _photo(folder / "d.jpg", "12:00:30")
    report = cluster_photos(folder, max_time_gap=10)
    (cluster,) = report["clusters"]
    assert cluster["images"] == ["a.jpg", "b.jpg", "c.jpg"]
    assert (cluster["start"], cluster["end"]) == ("2025-01-02T12:00:00", "2025-01-02T13:00:10+01:00")
    assert cluster["duration_seconds"] == 10
    assert report["unplaced"] == [{"path": "d.jpg", "reason": "below_min_count"}]
    page = _page(tmp_path, "--max-time-gap", "10")
    assert page.count("12:00 local&ndash;13:00 UTC+01:00") == 2
    assert "Times marked local are camera local time" in page


def test_offset_validation(tmp_path: Path) -> None:
    """Handle Z and isolate malformed or unrepresentable offsets before sorting.

    Args:
        tmp_path: Temporary working directory.
    """
    folder = tmp_path / "photos"
    _photo(folder / "a.jpg", offset="Z")
    _photo(folder / "b.jpg", "17:30:01", offset="+05:30")
    for i, value in enumerate(["+24:00", "-07:60", "bad", "+00:00:30", "+12:13:10.123"]):
        _photo(folder / f"bad{i}.jpg", offset=value)
    _photo(folder / "early.jpg", "00:00:00", offset="+01:00", date="0001:01:01")
    report = cluster_photos(folder)
    (cluster,) = report["clusters"]
    assert cluster["images"] == ["a.jpg", "b.jpg"]
    assert cluster["start"] == "2025-01-02T12:00:00+00:00"
    assert cluster["end"] == "2025-01-02T17:30:01+05:30"
    assert cluster["duration_seconds"] == 1
    assert [item["reason"] for item in report["unplaced"]] == ["missing_or_invalid_time"] * 6
    assert "12:00 UTC&ndash;17:30 UTC+05:30" in _page(tmp_path)


def test_mixed_calendar_dates(tmp_path: Path) -> None:
    """Keep dates explicit across midnight and preserve order when a date recurs.

    Args:
        tmp_path: Temporary working directory.
    """
    folder = tmp_path / "photos"
    _photo(folder / "a.jpg", "00:10:00", offset="+05:30")
    _photo(folder / "b.jpg", "18:45:00", date="2025:01:01")
    (cluster,) = cluster_photos(folder)["clusters"]
    assert cluster["duration_seconds"] == 300
    page = _page(tmp_path)
    assert "Jan 1, 2025 to Jan 2, 2025" in page
    assert page.count("00:10 UTC+05:30&ndash;2025-01-01 18:45 local") == 2
    assert 'class="tl-info">00:10 UTC+05:30&ndash; 2025-01-01 18:45 local' in page

    _photo(folder / "c.jpg", "01:30:00", offset="+05:30")
    page = _page(tmp_path, "--min-count", "1", "--max-time-gap", "60")
    assert re.findall(r'class="tl-row" href="#c(\d+)"', page) == ["1", "2", "3"]
    for left, width in re.findall(r"left:([0-9.]+)%;width:([0-9.]+)%", page):
        assert 0 <= float(left) < 100 and 0 < float(width) <= 100 - float(left) + 1e-6


def _write_text_model(folder: Path, points: list[tuple], offsets: dict[tuple[int, int], tuple] | None = None) -> None:
    """Write a two-camera PINHOLE COLMAP text model whose observations are exact projections.

    Camera 1 sits at the origin looking along +z. Camera 2 sits at x = 2 looking along -x.

    Args:
        folder: Output directory.
        points: (x, y, z) world points, all visible to both cameras.
        offsets: Pixel offsets added to the observation of point j in image i, keyed by (i, j).
    """
    offsets = offsets or {}
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "cameras.txt").write_text("# id model w h params\n1 PINHOLE 640 480 500 400 320 240\n")
    half = math.sqrt(0.5)
    poses = {1: ((1, 0, 0, 0), (0, 0, 0)), 2: ((half, 0, half, 0), (0, 0, 2))}
    lines = ["# images"]
    for i, (q, t) in poses.items():
        iRw = colmap_io.qvec2rotmat(np.array(q, dtype=float))
        observations = []
        for j, xyz in enumerate(points):
            x, y, z = iRw @ np.array(xyz, dtype=float) + np.array(t, dtype=float)
            du, dv = offsets.get((i, j), (0, 0))
            observations.append(f"{500 * x / z + 320 + du} {400 * y / z + 240 + dv} {j}")
        lines += [f"{i} {' '.join(map(str, q))} {' '.join(map(str, t))} 1 view{i}.jpg", " ".join(observations)]
    (folder / "images.txt").write_text("\n".join(lines) + "\n")
    rows = [f"{j} {x} {y} {z} {10 * j % 256} 128 255 0.5 1 {j} 2 {j}" for j, (x, y, z) in enumerate(points)]
    (folder / "points3D.txt").write_text("# points\n" + "\n".join(rows) + "\n")


def _grid() -> list[tuple]:
    """Twenty points around (0, 0, 5) and one far outlier.

    Returns:
        World points.
    """
    return [(0.1 * (k % 5) - 0.2, 0.1 * (k // 5) - 0.2, 5.0 + 0.05 * k) for k in range(20)] + [(1.0, 1.0, 400.0)]


def test_camera_axes() -> None:
    """Convert COLMAP quaternions and translations to world-frame centers and axes."""
    half = math.sqrt(0.5)
    center, right, up, forward = exporter.camera_axes(np.array([1.0, 0, 0, 0]), np.array([1.0, 2, 3]))
    np.testing.assert_allclose(center, [-1, -2, -3])
    np.testing.assert_allclose(np.stack([right, up, forward]), [[1, 0, 0], [0, -1, 0], [0, 0, 1]], atol=1e-12)
    center, right, up, forward = exporter.camera_axes(np.array([half, 0, half, 0]), np.array([0, 0, 2.0]))
    np.testing.assert_allclose(
        np.stack([center, right, up, forward]), [[2, 0, 0], [0, 0, 1], [0, -1, 0], [-1, 0, 0]], atol=1e-12
    )


def test_projection_models() -> None:
    """Apply COLMAP radial and tangential distortion."""
    point = np.array([[1.0, 0.0, 1.0]])
    camera = colmap_io.Camera(1, "OPENCV", 640, 480, np.array([100, 100, 0, 0, 0.1, 0, 0.01, 0]))
    np.testing.assert_allclose(exporter.project(camera, point), [[110, 1]])
    camera = colmap_io.Camera(1, "SIMPLE_RADIAL", 640, 480, np.array([100, 5, 6, 0.1]))
    np.testing.assert_allclose(exporter.project(camera, point), [[115, 6]])
    assert exporter.vertical_fov_deg(colmap_io.Camera(1, "PINHOLE", 640, 480, np.array([500, 240, 320, 240]))) == 90


def test_export_roundtrip(tmp_path: Path) -> None:
    """Export a text model through the CLI and check the schema, error, filtering and rounding.

    Args:
        tmp_path: Temporary directory.
    """
    sparse = tmp_path / "sparse"
    _write_text_model(sparse, _grid(), offsets={(1, 0): (3, 4), (2, 5): (-6, 8)})
    meta = tmp_path / "meta.json"
    meta.write_text(json.dumps({"cluster_id": 13, "title": "Old", "input_images": 3, "config": "sift"}))
    out = tmp_path / "out" / "c13.json"
    command = [sys.executable, str(EXPORT_SCRIPT), str(sparse), "-o", str(out), "--metadata", str(meta)]
    command += ["--title", "Fountain", "--runtime-seconds", "45.2", "--hardware", "M2 laptop"]
    command += ["--outlier-percentile", "95"]
    subprocess.run(command, check=True, capture_output=True)
    data = json.loads(out.read_text())
    assert set(data) == {"cluster_id", "title", "stats", "center", "scale", "points", "cameras"}
    assert (data["cluster_id"], data["title"]) == (13, "Fountain")
    stats = data["stats"]
    # Two of the 42 observations are off by 5 and 10 pixels; the rest project exactly.
    assert stats["mean_reproj_error_px"] == pytest.approx(15 / 42, abs=1e-3)
    assert stats == {
        "input_images": 3,
        "registered_cameras": 2,
        "num_points3d": 21,
        "displayed_points3d": 20,
        "mean_reproj_error_px": stats["mean_reproj_error_px"],
        "runtime_seconds": 45.2,
        "config": "sift",
        "hardware": "M2 laptop",
    }
    world = np.array([p[:3] for p in data["points"]]) * data["scale"] + np.array(data["center"])
    assert world[:, 2].max() < 7  # The far outlier at z = 400 was dropped.
    assert np.abs(np.array([p[:3] for p in data["points"]])).max() <= 1.0001
    for point in data["points"]:
        assert all(round(v, 4) == v for v in point[:3])
        assert all(isinstance(c, int) and 0 <= c <= 255 for c in point[3:])
    cam1, cam2 = data["cameras"]
    assert cam1["name"] == "view1.jpg" and cam1["fov_deg"] == pytest.approx(61.93, abs=0.01)
    assert cam1["fov_x_deg"] == pytest.approx(math.degrees(2 * math.atan(320 / 500)), abs=0.01)
    assert (cam1["right"], cam1["up"], cam1["forward"]) == ([1, 0, 0], [0, -1, 0], [0, 0, 1])
    np.testing.assert_allclose(np.array(cam2["center"]) * data["scale"] + data["center"], [2, 0, 0], atol=1e-3)


def test_colmap_image_names(tmp_path: Path) -> None:
    """Preserve UTF-8 and whitespace through text and binary exports.

    Args:
        tmp_path: Temporary sparse model directory.
    """
    _write_text_model(tmp_path, _grid())
    path = tmp_path / "images.txt"
    names = ["Tower and cables of the Golden Gate bridge in San Francisco 64.jpg", "Baha'i gardens in Haifa 02.jpg"]
    path.write_text(path.read_text().replace("view1.jpg", names[0]).replace("view2.jpg", names[1]))
    model = exporter.load_model(tmp_path)
    assert [image.name for image in model.images.values()] == names
    info = exporter.ClusterInfo(1, "t", None, None, None, None)
    assert [cam["name"] for cam in exporter.export_cluster(model, info)["cameras"]] == sorted(names)
    model.images[1] = model.images[1]._replace(name="Zürich  01.jpg")
    colmap_io.write_model(*model, str(tmp_path), ext=".bin")
    binary = exporter.load_model(tmp_path)
    assert binary.images[1].name == "Zürich  01.jpg"
    assert binary.images[2].name == names[1]
    assert exporter.export_cluster(binary, info) == exporter.export_cluster(model, info)


def test_export_byte_budget(tmp_path: Path) -> None:
    """Count the final newline and fail clearly if cameras alone exceed the limit.

    Args:
        tmp_path: Temporary sparse model directory.
    """
    _write_text_model(tmp_path, _grid())
    target = tmp_path / "model.json"
    command = [sys.executable, str(EXPORT_SCRIPT), str(tmp_path), "-o", str(target)]
    subprocess.run(command, check=True)
    limit = target.stat().st_size - 1
    subprocess.run([*command, "--max-bytes", str(limit)], check=True)
    assert target.stat().st_size <= limit
    result = subprocess.run([*command, "--max-bytes", "100"], capture_output=True, text=True)
    assert result.returncode == 2 and "exceeding --max-bytes 100" in result.stderr


def test_export_binary_and_limits(tmp_path: Path) -> None:
    """Read the binary format and shrink the cloud to the point and byte limits.

    Args:
        tmp_path: Temporary directory.
    """
    _write_text_model(tmp_path / "txt", _grid())
    model = exporter.load_model(tmp_path / "txt")
    (tmp_path / "bin").mkdir()
    colmap_io.write_model(model.cameras, model.images, model.points3d, str(tmp_path / "bin"), ext=".bin")
    binary = exporter.load_model(tmp_path / "bin")
    info = exporter.ClusterInfo(1, "t", None, None, None, None)
    full = exporter.export_cluster(binary, info, percentile=100)
    assert full == exporter.export_cluster(model, info, percentile=100)
    assert full["stats"]["displayed_points3d"] == 21 and full["stats"]["mean_reproj_error_px"] == 0
    few = exporter.export_cluster(model, info, max_points=5, percentile=100)
    assert few["stats"]["displayed_points3d"] == 5
    assert all(p in full["points"] for p in few["points"])
    small = exporter.export_cluster(model, info, max_bytes=900, percentile=100)
    assert 0 < small["stats"]["displayed_points3d"] < 21
    assert len(json.dumps(small, separators=(",", ":"))) <= 900
    with pytest.raises(FileNotFoundError):
        exporter.load_model(tmp_path)


class _Tags(HTMLParser):
    """Collect script bodies and check that container elements are balanced."""

    VOID = {"meta", "img", "br", "input", "link", "circle", "path", "rect"}

    def __init__(self) -> None:
        """Start with an empty element stack."""
        super().__init__()
        self.stack: list[str] = []
        self.scripts: list[tuple[str | None, str]] = []
        self.errors: list[str] = []

    def handle_starttag(self, tag: str, attrs: list) -> None:
        """Push a non-void element.

        Args:
            tag: Element name.
            attrs: Attribute pairs.
        """
        if tag == "script":
            self.scripts.append((dict(attrs).get("type"), ""))
        if tag not in self.VOID:
            self.stack.append(tag)

    def handle_startendtag(self, tag: str, attrs: list) -> None:
        """Ignore self-closing SVG elements.

        Args:
            tag: Element name.
            attrs: Attribute pairs.
        """

    def handle_endtag(self, tag: str) -> None:
        """Pop the matching element.

        Args:
            tag: Element name.
        """
        if not self.stack or self.stack[-1] != tag:
            self.errors.append(f"unexpected </{tag}> with open {self.stack[-3:]}")
            return
        self.stack.pop()

    def handle_data(self, data: str) -> None:
        """Accumulate script text.

        Args:
            data: Text content.
        """
        if self.stack and self.stack[-1] == "script":
            kind, text = self.scripts[-1]
            self.scripts[-1] = (kind, text + data)


def test_reconstruction_page(tmp_path: Path) -> None:
    """Embed the 3D viewer and stats in one cluster card only when asked.

    Args:
        tmp_path: Temporary working directory.
    """
    folder = tmp_path / "photos"
    _photo(folder / "a.jpg")
    _photo(folder / "b.jpg", "12:10:00")
    _photo(folder / "c.jpg", "15:00:00")
    _photo(folder / "d.jpg", "15:10:00")
    _write_text_model(tmp_path / "sparse", _grid(), offsets={(1, 0): (3, 4)})
    export = tmp_path / "exports" / "c2 <3d>.json"
    command = [sys.executable, str(EXPORT_SCRIPT), "sparse", "-o", str(export), "--cluster-id", "2"]
    command += ["--input-images", "2", "--runtime-seconds", "75", "--config", "<sift>", "--hardware", "rig"]
    subprocess.run(command, cwd=tmp_path, check=True, capture_output=True)

    data = json.loads(export.read_text())
    literal = '</script><b title="test">A & B</b>'
    data["title"] = data["cameras"][0]["name"] = data["stats"]["hardware"] = literal
    export.write_text(json.dumps(data))

    plain = _page(tmp_path)
    assert "<script" not in plain and "http" not in plain and "r3d" not in plain

    page = _page(tmp_path, "--reconstruction", f"2={export}")
    assert "http" not in page
    assert literal not in page
    assert page.count("&lt;/script&gt;&lt;b title=&quot;test&quot;&gt;A &amp; B&lt;/b&gt;") == 2
    assert page.count('class="r3d"') == 1 and 'href="#c2-3d"' in page and "Jump to 3D reconstruction" in page
    card = page[page.index('id="c2"') :]
    assert card.index('id="c2-3d"') < card.index("Show file names")
    assert page.index('id="c1"') < page.index('id="c2"') < page.index('id="c2-3d"')
    for text in (
        "<dt>Registered cameras</dt><dd>2 / 2</dd>",
        "<dd>21 (20 shown)</dd>",
        "<dd>0.12 px</dd>",
        "<dd>1 min</dd>",
    ):
        assert text in page
    assert "<dd>&lt;sift&gt;</dd>" in page and "<sift>" not in page and "touch-action:none" in page
    assert re.findall(r'data-act="(\w+)"', page) == ["reset", "cameras", "smaller", "bigger", "spin"]

    tags = _Tags()
    tags.feed(page)
    tags.close()
    assert not tags.errors and tags.stack == []
    (payload,) = [text for kind, text in tags.scripts if kind == "application/json"]
    assert json.loads(payload) == json.loads(export.read_text())
    (code,) = [text for kind, text in tags.scripts if kind is None]
    assert code.strip() == (SCRIPTS / "cluster_3d_viewer.js").read_text().strip()
    node = shutil.which("node")
    if node:
        (tmp_path / "viewer.js").write_text(code)
        subprocess.run([node, "--check", str(tmp_path / "viewer.js")], check=True)

    bad = subprocess.run(
        [sys.executable, str(SCRIPT), "photos", "--output-dir", "out", "--reconstruction", f"9={export}"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
    )
    assert bad.returncode == 2 and "no cluster 9" in bad.stderr


def test_reconstruction_fetch(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Fetch large exports by a URL relative to the page instead of embedding them.

    Args:
        tmp_path: Temporary directory.
        monkeypatch: Lowers the embedding limit.
    """
    export = tmp_path / "exports" / "c 1.json"
    export.parent.mkdir()
    export.write_text(json.dumps({"stats": {"registered_cameras": 1, "num_points3d": 0}, "points": [], "cameras": []}))
    monkeypatch.setattr(report_cli, "INLINE_MAX_BYTES", 10)
    rec = report_cli.load_reconstruction(1, export, tmp_path / "out")
    assert (rec.src, rec.inline) == ("../exports/c%201.json", False)
    html = report_cli._viewer(rec)
    assert 'data-src="../exports/c%201.json"' in html and "application/json" not in html
    export.write_text("[]")
    with pytest.raises(ValueError):
        report_cli.load_reconstruction(1, export, tmp_path)
