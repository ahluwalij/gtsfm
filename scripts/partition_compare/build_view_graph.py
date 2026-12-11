"""Build and save the verified gerrard-hall-100 view graph with GTSfM's own front end.

Runs exactly the steps ``SceneOptimizer.run`` performs before graph partitioning:
image-pair retrieval, then global two-view verification (``verify_visibility_graph``).
The surviving edges and their verified inlier counts (the ``edge_weights`` that
#1174's partitioners receive) are written to JSON so every partitioner is scored on
the identical graph.

Front-end settings mirror the CI benchmark row for gerrard-hall-100
(.github/workflows/ci.yml: ``unified`` config + ``sift_brute_force`` correspondences,
max_frame_lookahead=15, colmap loader, max_resolution=760, share_intrinsics).

Usage:
    python scripts/partition_compare/build_view_graph.py \
        --dataset_dir benchmarks/gerrard-hall/sparse --images_dir benchmarks/gerrard-hall/images \
        --out results/gerrard_hall_100_view_graph.json
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from gtsfm.runner import GtsfmRunner
from gtsfm.scene_optimizer import verify_visibility_graph
from gtsfm.common.outputs import prepare_output_paths

from compare_partitions import colmap_centers


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", required=True)
    parser.add_argument("--images_dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--num_workers", type=int, default=4)
    parser.add_argument("--output_root", default="/tmp/gtsfm_partition_compare")
    args = parser.parse_args()

    runner_args = [
        "--loader", "colmap",
        "--dataset_dir", args.dataset_dir,
        "--images_dir", args.images_dir,
        "--config_name", "unified",
        "--correspondence_generator_config_name", "sift_brute_force",
        "--max_frame_lookahead", "15",
        "--max_resolution", "760",
        "--share_intrinsics",
        "--num_workers", str(args.num_workers),
        "--output_root", args.output_root,
    ]
    runner = GtsfmRunner(runner_args)
    client = runner._create_dask_client()
    try:
        so = runner._construct_scene_optimizer()
        t0 = time.time()
        output_paths = prepare_output_paths(so.output_root, None)
        _, retrieval_graph, _ = so._run_retriever(client, output_paths)
        image_future_map = so.loader.get_image_futures(client)
        one_view_data_dict = so.loader.get_one_view_data_dict()
        _, v_corr_idxs_dict = verify_visibility_graph(
            client,
            so.cluster_optimizer.correspondence_generator,
            so.cluster_optimizer.two_view_estimator,
            so.loader,
            image_future_map,
            one_view_data_dict,
            retrieval_graph,
        )
        elapsed = time.time() - t0
        edges = sorted(
            [int(i), int(j), int(c.shape[0])] for (i, j), c in v_corr_idxs_dict.items() if c is not None
        )
        payload = {
            "dataset": "gerrard-hall-100",
            "num_images": len(so.loader),
            "image_filenames": list(so.loader.image_filenames()),
            "front_end": {"runner_args": runner_args, "branch": "recursive-metis-partitioner (PR #1174)"},
            "retrieval_edges": len(retrieval_graph),
            "verified_edges": len(edges),
            "edges_i_j_inliers": edges,
            "elapsed_sec": round(elapsed, 1),
            # COLMAP ground-truth camera centers, used only to lay out the plot.
            "colmap_gt_centers": colmap_centers(Path(args.dataset_dir) / "images.txt"),
        }
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(payload, indent=1))
        print(f"wrote {args.out}: {len(edges)}/{len(retrieval_graph)} verified edges in {elapsed:.0f}s")
    finally:
        client.close()


if __name__ == "__main__":
    main()
