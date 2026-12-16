# Photo cluster demo

`clusters.html` is a single offline page produced by `scripts/cluster_photos.py` from 291 public photos.
It shows 25 clusters grouped by capture time and GPS position.

Command used:

```sh
python scripts/cluster_photos.py dataset --output-dir docs/demo --gps-radius 250 --max-time-gap 30m \
  --credit 'Photos from Wikimedia Commons by Guillaume Paumier (Guillom) and others, CC BY 3.0 / CC BY-SA 3.0. See ATTRIBUTION.md.'
```

The photos are Wikimedia Commons files, mostly by Guillaume Paumier, under CC BY 3.0 and CC BY-SA 3.0
(a few edge-case files use CC BY 4.0 or CC BY-SA 2.0). `ATTRIBUTION.md` lists every file, its author, license and source page.
The thumbnails embedded in `clusters.html` are small crops of those photos and carry the same credits.

The demo set also contains a few real Commons files without GPS or capture time, two HEIC conversions,
one JPEG with its orientation tag changed, and deliberately broken files, to show that such files are
skipped or handled without stopping the run.

`clusters.json` holds the cluster membership and the unplaced files with reasons.

The detector only groups photos. It does not reconstruct scenes or produce 3D output.
