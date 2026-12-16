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

The script recursively scans JPEG, PNG, HEIC and HEIF files, and ignores hidden files such as macOS `._*`
resource forks. HEIC and HEIF need `pillow-heif`; without it those files are listed as `heic_unsupported`.
Unreadable images produce warnings. Images without a usable EXIF `DateTimeOriginal` or GPS position
are listed as unplaced and do not break a run. Capture times use `SubSecTimeOriginal` to microsecond
precision and `OffsetTimeOriginal` to convert to UTC. A missing offset is treated as UTC.

Photos are sorted by capture time, then path. Each photo joins the current run if both limits are met,
including equality. Exceeding either limit starts a new run. A run may span more than the time gap.
Short runs appear in `unplaced` with reason `below_min_count`. Retained clusters are numbered from 1
in time order.

## Example output

The command above ran on three generated images at the same location. The first two were exactly
30 minutes apart. The third arrived 90 minutes later and formed a run of one. The resulting
`out/clusters.json` was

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
      "start": "2025-01-02T12:00:00+00:00",
      "end": "2025-01-02T12:30:00+00:00",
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
