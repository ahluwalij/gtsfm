"""Export a GTSfM COLMAP sparse model as compact JSON for the phone-friendly 3D viewer in clusters.html.

The output keeps the real reconstruction statistics, the camera poses as viewer-ready axes and a
point cloud that is centered, scaled to roughly unit radius and trimmed to a web-friendly size:
far outliers beyond a distance percentile are dropped, then points are subsampled uniformly at
random (with a fixed seed) until the file fits the byte budget.

World coordinates are recovered as ``point * scale + center``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import thirdparty.colmap.scripts.python.read_write_model as colmap_io

MAX_POINTS = 15000
MAX_BYTES = 500_000
OUTLIER_PERCENTILE = 99.0

# COLMAP camera models whose projection is implemented below, keyed by model name.
SUPPORTED_MODELS = {"SIMPLE_PINHOLE", "PINHOLE", "SIMPLE_RADIAL", "RADIAL", "OPENCV"}


class Model(NamedTuple):
    """A COLMAP sparse model as returned by the thirdparty COLMAP readers."""

    cameras: dict
    images: dict
    points3d: dict


class ClusterInfo(NamedTuple):
    """Report metadata that the COLMAP files do not hold."""

    cluster_id: int | None
    title: str
    input_images: int | None
    runtime_seconds: float | None
    config: str | None
    hardware: str | None


def load_model(sparse_dir: Path) -> Model:
    """Read cameras, images and points3D from a COLMAP sparse directory, preferring binary files.

    Args:
        sparse_dir: Directory with cameras/images/points3D as .bin or .txt.

    Returns:
        The parsed model.
    """
    for ext, readers in (
        (".bin", (colmap_io.read_cameras_binary, colmap_io.read_images_binary, colmap_io.read_points3D_binary)),
        (".txt", (colmap_io.read_cameras_text, colmap_io.read_images_text, colmap_io.read_points3D_text)),
    ):
        paths = [sparse_dir / f"{name}{ext}" for name in ("cameras", "images", "points3D")]
        if all(path.is_file() for path in paths):
            return Model(*(read(str(path)) for read, path in zip(readers, paths)))
    raise FileNotFoundError(f"No cameras, images and points3D (.bin or .txt) in {sparse_dir}")


def camera_axes(qvec: np.ndarray, tvec: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Convert a COLMAP world-to-camera pose into the camera center and axes in world coordinates.

    COLMAP cameras look along +z with +x right and +y down, and store iRw as a (w, x, y, z) quaternion.

    Args:
        qvec: Quaternion of the world-to-camera rotation.
        tvec: World-to-camera translation.

    Returns:
        Center, right, up and forward vectors in world coordinates.
    """
    iRw = colmap_io.qvec2rotmat(np.asarray(qvec, dtype=float))
    center = -iRw.T @ np.asarray(tvec, dtype=float)
    return center, iRw[0], -iRw[1], iRw[2]


def _focal_lengths(camera: Any) -> tuple[float, float]:
    """Return fx and fy of a COLMAP camera.

    Args:
        camera: COLMAP camera with model and params.

    Returns:
        Horizontal and vertical focal lengths in pixels.
    """
    params = camera.params
    if camera.model in {"PINHOLE", "OPENCV", "FULL_OPENCV", "OPENCV_FISHEYE", "THIN_PRISM_FISHEYE", "FOV"}:
        return float(params[0]), float(params[1])
    return float(params[0]), float(params[0])


def vertical_fov_deg(camera: Any) -> float:
    """Compute the vertical field of view of a COLMAP camera.

    Args:
        camera: COLMAP camera with model, height and params.

    Returns:
        Field of view in degrees.
    """
    _, fy = _focal_lengths(camera)
    return math.degrees(2 * math.atan2(camera.height / 2, fy))


def project(camera: Any, points_cam: np.ndarray) -> np.ndarray:
    """Project points in camera coordinates to pixels with COLMAP's distortion model.

    Args:
        camera: COLMAP camera of a supported model.
        points_cam: (N, 3) points in front of the camera.

    Returns:
        (N, 2) pixel coordinates.
    """
    p = [float(v) for v in camera.params]
    model = camera.model
    if model == "SIMPLE_PINHOLE":
        fx = fy = p[0]
        cx, cy, k1, k2, p1, p2 = p[1], p[2], 0.0, 0.0, 0.0, 0.0
    elif model == "PINHOLE":
        fx, fy, cx, cy = p
        k1 = k2 = p1 = p2 = 0.0
    elif model == "SIMPLE_RADIAL":
        fx = fy = p[0]
        cx, cy, k1, k2, p1, p2 = p[1], p[2], p[3], 0.0, 0.0, 0.0
    elif model == "RADIAL":
        fx = fy = p[0]
        cx, cy, k1, k2, p1, p2 = p[1], p[2], p[3], p[4], 0.0, 0.0
    elif model == "OPENCV":
        fx, fy, cx, cy, k1, k2, p1, p2 = p
    else:
        raise ValueError(f"Unsupported camera model {model}")
    u = points_cam[:, 0] / points_cam[:, 2]
    v = points_cam[:, 1] / points_cam[:, 2]
    r2 = u * u + v * v
    radial = 1 + k1 * r2 + k2 * r2 * r2
    du = 2 * p1 * u * v + p2 * (r2 + 2 * u * u)
    dv = p1 * (r2 + 2 * v * v) + 2 * p2 * u * v
    return np.column_stack([fx * (u * radial + du) + cx, fy * (v * radial + dv) + cy])


def mean_reprojection_error(model: Model) -> float | None:
    """Average the pixel distance between every observation and its projected 3D point.

    Falls back to the mean of the per-point ERROR column when a camera model is not supported.

    Args:
        model: Parsed COLMAP model.

    Returns:
        Mean error in pixels, or None without observations.
    """
    if any(camera.model not in SUPPORTED_MODELS for camera in model.cameras.values()):
        errors = [point.error for point in model.points3d.values() if len(point.image_ids)]
        return float(np.mean(errors)) if errors else None
    total, count = 0.0, 0
    for image in model.images.values():
        ids = np.asarray(image.point3D_ids, dtype=np.int64)
        keep = np.array([pid != -1 and int(pid) in model.points3d for pid in ids], dtype=bool)
        if not keep.any():
            continue
        xyz = np.array([model.points3d[int(pid)].xyz for pid in ids[keep]], dtype=float)
        iRw = colmap_io.qvec2rotmat(image.qvec)
        points_cam = xyz @ iRw.T + np.asarray(image.tvec, dtype=float)
        front = points_cam[:, 2] > 1e-9
        if not front.any():
            continue
        uv = project(model.cameras[image.camera_id], points_cam[front])
        total += float(np.linalg.norm(uv - np.asarray(image.xys)[keep][front], axis=1).sum())
        count += int(front.sum())
    return total / count if count else None


def filter_outliers(xyz: np.ndarray, percentile: float) -> np.ndarray:
    """Select points no farther from the median than the given distance percentile.

    Args:
        xyz: (N, 3) points.
        percentile: Distance percentile in (0, 100]; 100 keeps every point.

    Returns:
        Boolean mask of points to keep.
    """
    if len(xyz) == 0 or percentile >= 100:
        return np.ones(len(xyz), dtype=bool)
    distances = np.linalg.norm(xyz - np.median(xyz, axis=0), axis=1)
    return distances <= np.percentile(distances, percentile)


def subsample(count: int, limit: int, seed: int = 0) -> np.ndarray:
    """Pick a uniform random subset of indices, in increasing order and reproducibly.

    Args:
        count: Number of available items.
        limit: Maximum number to keep.
        seed: Random seed.

    Returns:
        Sorted indices.
    """
    if count <= limit:
        return np.arange(count)
    return np.sort(np.random.default_rng(seed).choice(count, size=max(limit, 0), replace=False))


def _rounded(values: np.ndarray, digits: int = 4) -> list[float]:
    """Round a vector to plain Python floats for compact JSON.

    Args:
        values: Numbers to round.
        digits: Decimal places.

    Returns:
        Rounded floats, with -0.0 normalized to 0.0.
    """
    return [round(float(v), digits) + 0.0 for v in values]


def _encode(data: dict[str, Any]) -> str:
    """Serialize without whitespace.

    Args:
        data: JSON-ready export.

    Returns:
        Compact JSON text.
    """
    return json.dumps(data, separators=(",", ":"), allow_nan=False)


def export_cluster(
    model: Model,
    info: ClusterInfo,
    max_points: int = MAX_POINTS,
    max_bytes: int = MAX_BYTES,
    percentile: float = OUTLIER_PERCENTILE,
) -> dict[str, Any]:
    """Build the viewer JSON for one reconstructed cluster.

    Args:
        model: Parsed COLMAP model.
        info: Cluster metadata.
        max_points: Maximum displayed points.
        max_bytes: Size budget for the compact JSON; points are dropped until it fits.
        percentile: Distance percentile used to drop far outliers.

    Returns:
        The JSON-ready export.
    """
    point_list = list(model.points3d.values())
    xyz = np.array([p.xyz for p in point_list], dtype=float).reshape(-1, 3)
    rgb = np.array([p.rgb for p in point_list], dtype=int).reshape(-1, 3)
    kept = np.flatnonzero(filter_outliers(xyz, percentile))
    image_list = sorted(model.images.values(), key=lambda image: image.name)
    axes = [camera_axes(image.qvec, image.tvec) for image in image_list]

    if len(kept):
        center = xyz[kept].mean(axis=0)
        scale = float(np.linalg.norm(xyz[kept] - center, axis=1).max())
    elif axes:
        center = np.mean([a[0] for a in axes], axis=0)
        scale = max((float(np.linalg.norm(a[0] - center)) for a in axes), default=0.0)
    else:
        center, scale = np.zeros(3), 0.0
    scale = scale if scale > 1e-12 else 1.0

    cameras = []
    for image, (cam_center, right, up, forward) in zip(image_list, axes):
        camera = model.cameras[image.camera_id]
        fx, fy = _focal_lengths(camera)
        cameras.append(
            {
                "name": image.name,
                "center": _rounded((cam_center - center) / scale),
                "right": _rounded(right),
                "up": _rounded(up),
                "forward": _rounded(forward),
                "fov_deg": round(vertical_fov_deg(camera), 2),
                "aspect": round(camera.width / camera.height, 4) if camera.height else 1.0,
            }
        )
        if fx != fy:
            # Image aspect alone only gives the horizontal angle for square pixels.
            cameras[-1]["fov_x_deg"] = round(math.degrees(2 * math.atan2(camera.width / 2, fx)), 2)
    error = mean_reprojection_error(model)
    data: dict[str, Any] = {
        "cluster_id": info.cluster_id,
        "title": info.title,
        "stats": {
            "input_images": info.input_images,
            "registered_cameras": len(image_list),
            "num_points3d": len(point_list),
            "displayed_points3d": 0,
            "mean_reproj_error_px": None if error is None else round(error, 3),
            "runtime_seconds": info.runtime_seconds,
            "config": info.config,
            "hardware": info.hardware,
        },
        "center": center.tolist(),
        "scale": scale,
        "points": [],
        "cameras": cameras,
    }
    normalized = (xyz - center) / scale
    limit = min(max_points, len(kept))
    while True:
        chosen = kept[subsample(len(kept), limit)]
        data["points"] = [_rounded(normalized[j]) + [int(c) for c in rgb[j]] for j in chosen]
        data["stats"]["displayed_points3d"] = len(chosen)
        size = len(_encode(data).encode("utf-8")) + 1  # Include the final newline.
        if size <= max_bytes:
            return data
        if limit == 0:
            raise ValueError(f"Metadata and cameras alone require {size} bytes, exceeding --max-bytes {max_bytes}")
        # Shrink proportionally with a small margin; the loop ends once the budget is met.
        limit = max(0, min(limit - 1, int(limit * max_bytes / size * 0.98)))


def _info(args: argparse.Namespace) -> ClusterInfo:
    """Merge the optional metadata JSON with command-line overrides.

    Args:
        args: Parsed arguments.

    Returns:
        Cluster metadata.
    """
    meta: dict[str, Any] = {}
    if args.metadata is not None:
        meta = json.loads(args.metadata.read_text(encoding="utf-8"))
        if not isinstance(meta, dict):
            raise ValueError("--metadata must hold a JSON object")
    for key in ("cluster_id", "title", "input_images", "runtime_seconds", "config", "hardware"):
        if getattr(args, key) is not None:
            meta[key] = getattr(args, key)
    cluster_id = meta.get("cluster_id")
    title = meta.get("title") or (f"Cluster {cluster_id}" if cluster_id is not None else "3D reconstruction")
    return ClusterInfo(
        cluster_id=None if cluster_id is None else int(cluster_id),
        title=str(title),
        input_images=None if meta.get("input_images") is None else int(meta["input_images"]),
        runtime_seconds=None if meta.get("runtime_seconds") is None else float(meta["runtime_seconds"]),
        config=None if meta.get("config") is None else str(meta["config"]),
        hardware=None if meta.get("hardware") is None else str(meta["hardware"]),
    )


def main() -> None:
    """Read a sparse model and write the compact viewer JSON."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sparse_dir", type=Path, help="COLMAP sparse output with cameras/images/points3D")
    parser.add_argument("--output", "-o", type=Path, required=True, help="JSON file to write")
    parser.add_argument("--metadata", type=Path, help="JSON object with any of the fields below")
    parser.add_argument("--cluster-id", type=int, help="Cluster number in clusters.json")
    parser.add_argument("--title", help="Viewer title")
    parser.add_argument("--input-images", type=int, help="Images given to GTSfM")
    parser.add_argument("--runtime-seconds", type=float, help="Reconstruction wall time")
    parser.add_argument("--config", help="GTSfM configuration name")
    parser.add_argument("--hardware", help="Machine the reconstruction ran on")
    parser.add_argument("--max-points", type=int, default=MAX_POINTS, help=f"Default {MAX_POINTS}")
    parser.add_argument("--max-bytes", type=int, default=MAX_BYTES, help=f"Default {MAX_BYTES}")
    parser.add_argument(
        "--outlier-percentile", type=float, default=OUTLIER_PERCENTILE, help="Use 100 to keep far points"
    )
    args = parser.parse_args()
    try:
        if args.max_points < 0 or args.max_bytes <= 0 or not 0 < args.outlier_percentile <= 100:
            raise ValueError("Limits must be positive and the percentile in (0, 100]")
        data = export_cluster(
            load_model(args.sparse_dir), _info(args), args.max_points, args.max_bytes, args.outlier_percentile
        )
        args.output.parent.mkdir(parents=True, exist_ok=True)
        text = _encode(data)
        args.output.write_text(text + "\n", encoding="utf-8")
    except (OSError, ValueError, KeyError) as exc:
        parser.error(str(exc))
    stats = data["stats"]
    print(
        f"{stats['registered_cameras']} cameras, {stats['displayed_points3d']} of {stats['num_points3d']} points, "
        f"{len(text) / 1000:.0f} kB -> {args.output}"
    )


if __name__ == "__main__":
    main()
