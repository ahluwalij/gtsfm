"""Optional: MERG3R's own image-similarity matrix (DINOv2 + patch MNN) for gerrard-hall-100.

Calls MERG3R's unmodified ``process_images`` and ``get_sim_matrix`` from a read-only clone
(https://github.com/LeoChengKX/MERG3R, CC BY-NC 4.0) on CPU. MERG3R defaults to DINOv3,
whose weights are gated; this uses its documented public fallback ``model_name="dinov2"``
and ``alpha=0.8`` (the main.py default; run.sh does not override it).
Rows/cols are reordered to the gtsfm loader's image order.

Usage: python merg3r_native_similarity.py --merg3r_dir DIR --images_dir DIR --graph G.json --out sim.npy
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--merg3r_dir", required=True)
    p.add_argument("--images_dir", required=True)
    p.add_argument("--graph", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--alpha", type=float, default=0.8)
    a = p.parse_args()
    sys.path.insert(0, str(Path(a.merg3r_dir).resolve()))
    from algos.utils import get_sim_matrix, process_images  # noqa: E402  (MERG3R, unmodified)

    images, names = process_images(a.images_dir, 1, "cpu", -1)
    sim = get_sim_matrix(images, model_name="dinov2", device="cpu", alpha=a.alpha).float().numpy()
    gtsfm_names = [Path(f).name for f in json.loads(Path(a.graph).read_text())["image_filenames"]]
    pos = {Path(n).name: k for k, n in enumerate(names)}
    order = [pos[n] for n in gtsfm_names]
    np.save(a.out, sim[np.ix_(order, order)])
    print(f"wrote {a.out} {sim.shape}")


if __name__ == "__main__":
    torch.set_grad_enabled(False)
    main()
