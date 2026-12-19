# Cluster Studio photos by time and location

From the repository root, run the script with Python and Pillow. It works offline without a running Studio server.

```sh
python scripts/cluster_photos.py photos --output-dir out --max-time-gap 30m --gps-radius 80 --min-count 2
```

Open `out/clusters.html` for the timeline, the map of cluster centers and a card per cluster with thumbnails.
The page is a single offline file and adapts to phone screens; tap a cluster in the timeline, map or chip list to
jump to its card. The script prints how many images were scanned, grouped and left unplaced, with counts by reason.
Use `out/clusters.json` for the image lists. Paths are relative to the input folder.
Both reports are replaced on each run. The output directory defaults to the current directory.

| Option | Default | Meaning |
| --- | --- | --- |
| `--max-time-gap` | `1800` | Maximum seconds between consecutive photos. Suffixes `s`, `m`, `h` and `d` are accepted. |
| `--gps-radius` | `100` | Maximum haversine distance in meters from the current cluster's spherical centroid. |
| `--min-count` | `2` | Minimum number of images to retain a cluster. |
| `--thumbnails` | `4` | Maximum embedded thumbnails per cluster. `0` disables thumbnails. |
| `--credit` | empty | Photo credit line shown at the bottom of `clusters.html`. |
| `--reconstruction` | none | `CLUSTER_ID=PATH` to show a 3D export in that cluster's card. Repeatable. |

The script recursively scans JPEG, PNG, HEIC and HEIF files, and ignores hidden files such as macOS `._*`
resource forks. HEIC and HEIF need `pillow-heif`; without it those files are listed as `heic_unsupported`.
Unreadable images produce warnings. Images without a usable EXIF `DateTimeOriginal` or GPS position
are listed as unplaced and do not break a run. Capture times use `SubSecTimeOriginal` to microsecond
precision.

When `OffsetTimeOriginal` is present, the time keeps that offset, for example `2025-01-02T12:00:00-07:30`,
and the page labels it `UTC-07:30`, or `UTC` for `+00:00`. Many cameras do not record an offset. Their
times stay as the camera's local clock, without `+00:00` or `Z` in `clusters.json`. The page labels them
`local` and says the times are camera local time. An offset made only of spaces and colons counts as
missing. The parser accepts signed offsets in `±HH:MM` form and treats `Z` as `+00:00`.
Malformed offsets leave the photo unplaced.

Photos are sorted by capture time, then path. Times with an offset are compared by their UTC instant.
Local times are compared as written, so a folder can mix both kinds. Each photo joins the current
run if both limits are met, including equality. Exceeding either limit starts a new run. A run may span more than the time gap.
Short runs appear in `unplaced` with reason `below_min_count`. Retained clusters are numbered from 1
in time order. The timeline groups consecutive clusters by their start date as recorded.
When the end date differs, the timeline and card include it alongside the end time.

## Example output

The command above ran on three generated images at the same location, without recorded UTC offsets.
The first two were exactly 30 minutes apart. The third arrived 90 minutes later and formed a run
of one. The resulting `out/clusters.json` was

```json
{
  "params": {
    "max_time_gap_seconds": 1800.0,
    "gps_radius_meters": 80.0,
    "min_count": 2
  },
  "totals": {
    "images": 3,
    "clustered": 2,
    "unplaced": 1,
    "clusters": 1
  },
  "clusters": [
    {
      "id": 1,
      "images": [
        "a.jpg",
        "trip/b.JPEG"
      ],
      "start": "2025-01-02T12:00:00",
      "end": "2025-01-02T12:30:00",
      "duration_seconds": 1800.0,
      "centroid": {
        "lat": 37.5,
        "lon": -122.25041666666667
      },
      "count": 2
    }
  ],
  "unplaced": [
    {
      "path": "later.png",
      "reason": "below_min_count"
    }
  ]
}
```

## 3D reconstructions

After GTSfM reconstructs a cluster, export its COLMAP sparse model (`cameras`, `images` and `points3D`
as `.txt` or `.bin`) to a compact JSON file and attach it to the report:

```sh
python scripts/export_cluster_3d.py results/cluster13/sparse -o out/cluster13_3d.json \
    --cluster-id 13 --input-images 13 --runtime-seconds 45.2 --config sift_front_end --hardware "Apple M2"
python scripts/cluster_photos.py photos --output-dir out --reconstruction 13=out/cluster13_3d.json
```

`--metadata FILE` reads the same fields from a JSON object. Options on the command line override it.
The exporter needs NumPy. It computes the mean reprojection error from every observation for
`SIMPLE_PINHOLE`, `PINHOLE`, `SIMPLE_RADIAL`, `RADIAL` and `OPENCV` cameras. For any other camera
model it falls back to the mean of the `ERROR` column in `points3D`.

To keep the file small, the exporter first drops points beyond the 99th percentile of distance from
the median (`--outlier-percentile`). It then picks a reproducible random subset of at most 15,000
points (`--max-points`). If the file would still be over 500 kB (`--max-bytes`), it drops more points.
If the cameras and metadata alone exceed the budget, the exporter reports the required size.
Camera names retain spaces and UTF-8 characters in both formats. The viewer uses the vertical
field of view (`fov_deg`) and image aspect ratio. For unequal focal lengths the exporter also
supplies the horizontal field of view (`fov_x_deg`).
Points and camera centers are centered and scaled to about unit radius. World coordinates are
`point * scale + center`. The file looks like this:

```json
{
  "cluster_id": 13,
  "title": "Cluster 13",
  "stats": {"input_images": 13, "registered_cameras": 12, "num_points3d": 4500, "displayed_points3d": 4500,
            "mean_reproj_error_px": 0.82, "runtime_seconds": 45.2, "config": "sift_front_end", "hardware": "Apple M2"},
  "center": [0.12, -0.4, 3.1],
  "scale": 2.7,
  "points": [[0.1234, -0.5, 0.25, 200, 180, 150]],
  "cameras": [{"name": "IMG_0001.jpg", "center": [0.0, 0.1, -0.9], "right": [1, 0, 0], "up": [0, -1, 0],
               "forward": [0, 0, 1], "fov_deg": 55.0, "aspect": 1.3333}]
}
```

With `--reconstruction`, the top of `clusters.html` gets a "Jump to 3D reconstruction" link. The
cluster's card shows the statistics and an interactive viewer. The viewer uses WebGL, falls back to a
2D canvas without it, and loads nothing from the network. On a phone, drag with one finger to orbit,
pinch to zoom and drag with two fingers to pan. With a mouse, drag to orbit, scroll to zoom and
right-drag or shift-drag to pan. Buttons reset the view, toggle the camera frames, change the point
size and turn on auto-rotation.

Exports up to 600 kB are embedded in the page, so it also works when opened from disk. Larger ones
are fetched by their path relative to `clusters.html`, which needs a web server such as GitHub Pages.
Without `--reconstruction`, the page contains no scripts.
