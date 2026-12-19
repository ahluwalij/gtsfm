# Photo cluster demo

`clusters.html` is a single offline page produced by `scripts/cluster_photos.py` from 291 public photos.
It shows 25 clusters grouped by capture time (EXIF camera local clock time) and GPS position, with an interactive
3D GTSfM reconstruction embedded on Cluster 3 (Golden Gate Bridge in San Francisco).

Commands used:

```sh
python scripts/export_cluster_3d.py /path/to/cluster3_colmap_sparse \
  --output docs/demo/cluster-3-3d.json \
  --cluster-id 3 \
  --title "Golden Gate Bridge in San Francisco" \
  --input-images 29 \
  --runtime-seconds 153.25 \
  --config "sift_front_end.yaml (COLMAP SIFT, exhaustive, 1024 px)" \
  --hardware "Apple M1 CPU (macOS)"

python scripts/cluster_photos.py dataset --output-dir docs/demo --gps-radius 250 --max-time-gap 30m \
  --reconstruction 3=docs/demo/cluster-3-3d.json \
  --credit 'Photos from Wikimedia Commons by Guillaume Paumier (Guillom) and others, CC BY 3.0 / CC BY-SA 3.0. See ATTRIBUTION.md.'
```

The photos are Wikimedia Commons files, mostly by Guillaume Paumier, under CC BY 3.0 and CC BY-SA 3.0
(a few edge-case files use CC BY 4.0 or CC BY-SA 2.0). `ATTRIBUTION.md` lists every file, its author, license and source page.
The thumbnails embedded in `clusters.html` are small crops of those photos and carry the same credits.

The demo set also contains a few real Commons files without GPS or capture time, two HEIC conversions,
one JPEG with its orientation tag changed, and deliberately broken files, to show that such files are
skipped or handled without stopping the run.

`clusters.json` holds the cluster membership and the unplaced files with reasons.
`cluster-3-3d.json` holds the exported sparse 3D point cloud (2,038 displayed of 2,059 triangulated points,
8 of 29 cameras registered, 0.209 px mean reprojection error) and camera poses for Cluster 3.
