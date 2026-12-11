"""Compare #1174's recursive partitioners against MERG3R's shortest-path/interleave split.

Every method partitions the SAME saved view graph (results/gerrard_hall_100_view_graph.json,
built by build_view_graph.py with GTSfM's own front end) at the SAME leaf-size cap, and
every partition is scored by the same code (partition_metrics.py).

Methods (all #1174 partitioners get the verified inlier counts as edge weights, as in SceneOptimizer)
  A1  RecursiveMetisPartitioner, overlap_cameras=5                (preset recursive_metis)
  A2  RecursiveWeightedMinCutPartitioner, overlap_cameras=5       (preset recursive_weighted_mincut)
  A3  RecursiveMetisPartitioner, overlap_participates_in_cuts     (preset recursive_metis_overlap;
      leaves stay <= cap INCLUDING the copied cameras, i.e. the same cap semantics as MERG3R)
  A4  RecursiveWeightedMinCutPartitioner, max_part_fraction=0.8   (preset recursive_weighted_mincut_80_20)
  B   MERG3R ShortestPath split, splitting_type="interleave", overlap=5, similarity = view-graph inliers
  B'  same split, similarity = MERG3R's own DINOv2+MNN matrix (optional, merg3r_native_similarity.py)
  C   ablation, not a MERG3R mode: B's shortest path cut into contiguous chunks (no interleave)

MERG3R attribution: the split below is a port of ``ShortestPath.split`` from
algos/sequence.py of https://github.com/LeoChengKX/MERG3R (commit 66c4b70, CC BY-NC 4.0,
(c) the MERG3R authors). The Hamiltonian-path solver ``most_similar_path`` is NOT copied:
it is imported unmodified from a read-only clone of that repo (see run.sh).
Adaptation: MERG3R builds its similarity matrix from DINO features; here the similarity is
the verified-inlier count of each view-graph edge (0 for non-edges), normalized to [0, 1],
so B sees the same graph as A1/A2.

Usage:  python compare_partitions.py --graph G.json --merg3r_dir DIR --out_dir results
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path

import numpy as np

from partition_metrics import build_graph, compute_metrics, summary_row

OVERLAP = 5


# ----------------------------------------------------------------------------- A: gtsfm
def gtsfm_leaves(partitioner_cls, edges, weights, cap: int, **kwargs) -> list[set[int]]:
    """Run a #1174 partitioner and return each leaf's cameras (native + borrowed overlap).

    The partitioner's own ``_PartitionNode`` tree is captured (rather than reading cameras off
    the leaf edge lists) so a native camera with no intra-leaf edge still counts, and shows up
    as a disconnected leaf instead of silently vanishing.
    """
    part = partitioner_cls(max_cameras=cap, overlap_cameras=OVERLAP, **kwargs)
    captured = {}
    original = part._to_cluster_tree

    def capture(node, all_edges):
        captured.setdefault("root", node)
        return original(node, all_edges)

    part._to_cluster_tree = capture
    tree = part.run(edges, edge_weights=weights)
    assert tree is not None

    leaves = []

    def walk(node):
        if node.left is None or node.right is None:
            leaves.append(set(node.keys) | set(node.borrowed))
        else:
            walk(node.left)
            walk(node.right)

    walk(captured["root"])
    # Cross-check against gtsfm's ClusterTree: every edge-bearing camera is accounted for.
    for leaf_tree, leaf in zip(tree.leaves(), leaves):
        assert set(leaf_tree.local_keys()) <= leaf
    return leaves


# ----------------------------------------------------------------------------- B: MERG3R
def merg3r_split(path: list[int], max_images: int, overlap: int, splitting_type: str = "interleave") -> list[list[int]]:
    """Port of MERG3R ``ShortestPath.split``. Returns subsets of camera ids.

    ``interleave`` is MERG3R's mode. ``contiguous`` is NOT a MERG3R mode: it is an ablation that
    chunks the same shortest path without interleaving (MERG3R's own ``original`` mode instead
    discards the path and uses input order, so it is not reproduced here).
    """
    num_subsets = math.floor(len(path) / max_images)
    new_path: list[int] = []
    if splitting_type == "interleave":
        for i in range(num_subsets):
            idx = i
            while idx < len(path):
                new_path.append(path[idx])
                idx += num_subsets
    elif splitting_type == "contiguous":
        new_path = list(path)
    else:
        raise ValueError(splitting_type)
    path = new_path

    subsets: list[list[int]] = []
    current = 0
    while current < len(path):
        subsets.append(path[current : current + max_images])
        current = current + max_images - overlap
        if current + overlap >= len(path):
            break

    # Resplit last two subsets if last subset is less than 50% of subset_size (as in MERG3R).
    if len(subsets) >= 2 and len(subsets[-1]) < 0.5 * max_images:
        combined, seen = [], set()
        for idx in subsets[-2] + subsets[-1]:
            if idx not in seen:
                combined.append(idx)
                seen.add(idx)
        split_point = (len(combined) + overlap) // 2
        subsets[-2] = combined[:split_point]
        subsets[-1] = combined[split_point - overlap :]
    return subsets


def load_merg3r_path_solver(merg3r_dir: Path):
    spec = importlib.util.spec_from_file_location("merg3r_shortest_path", merg3r_dir / "algos" / "shortest_path.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.most_similar_path


def inlier_similarity(num_images: int, weights: dict[tuple[int, int], int]) -> np.ndarray:
    sim = np.zeros((num_images, num_images), dtype=np.float32)
    top = max(weights.values())
    for (i, j), w in weights.items():
        sim[i, j] = sim[j, i] = w / top
    return sim


# ----------------------------------------------------------------------------- report
def colmap_centers(colmap_images_txt: Path) -> dict[str, list[float]]:
    """Ground-truth camera centers by image name from a COLMAP images.txt (used only for the plot)."""
    from scipy.spatial.transform import Rotation

    centers = {}
    lines = [l for l in colmap_images_txt.read_text().splitlines() if l and not l.startswith("#")]
    for line in lines[0::2]:
        tok = line.split()
        qw, qx, qy, qz, tx, ty, tz = map(float, tok[1:8])
        R = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
        centers[tok[9]] = (-R.T @ np.array([tx, ty, tz])).tolist()
    return centers


def camera_xy(centers: dict[str, list[float]], filenames: list[str]) -> dict[int, np.ndarray] | None:
    """Project camera centers onto their best-fit plane."""
    names = [Path(f).name for f in filenames]
    if not centers or not all(n in centers for n in names):
        return None
    pts = np.array([centers[n] for n in names])
    pts = pts - pts.mean(0)
    _, _, vt = np.linalg.svd(pts, full_matrices=False)
    xy = pts @ vt[:2].T
    return {i: xy[i] for i in range(len(names))}


def plot(results, graph, xy, out_png: Path, plot_cap: int) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import networkx as nx

    caps = sorted({cap for _, cap, _ in results}, reverse=True)
    methods = list(dict.fromkeys(name for name, _, _ in results))
    palette = ["tab:blue", "tab:cyan", "tab:green", "tab:olive", "tab:red", "tab:orange", "tab:gray"]
    colors = dict(zip(methods, palette))
    fig = plt.figure(figsize=(26, 17))
    grid = fig.add_gridspec(3, 12, height_ratios=[1.1, 1, 1])

    # Row 1: leaf sizes per method, one panel per cap. Solid = cameras only in this leaf,
    # hatched = cameras also in another leaf (overlap). Dashed line = the cap.
    for col, cap in enumerate(caps):
        ax = fig.add_subplot(grid[0, 4 * col : 4 * col + 4])
        x, ticks = 0.0, []
        for name in methods:
            leaves = next(l for n, c, l in results if n == name and c == cap)
            count: dict[int, int] = {}
            for leaf in leaves:
                for cam in leaf:
                    count[cam] = count.get(cam, 0) + 1
            start = x
            for leaf in leaves:
                shared = sum(1 for cam in leaf if count[cam] > 1)
                ax.bar(x, len(leaf) - shared, width=0.9, color=colors[name])
                ax.bar(x, shared, bottom=len(leaf) - shared, width=0.9, color=colors[name], alpha=0.35, hatch="//")
                x += 1
            ticks.append((start + x - 1) / 2)
            x += 1.2
        ax.axhline(cap, color="k", ls="--", lw=1)
        ax.set_xticks(ticks, [m.split(" ")[0] for m in methods])
        ax.set_ylabel("cameras per leaf")
        ax.set_title(f"leaf sizes at cap {cap} (hatched = camera also in another leaf)")

    # Rows 2-3: cameras at their COLMAP ground-truth positions, colored by leaf.
    pos = xy if xy is not None else nx.spring_layout(graph, seed=0)
    cmap = plt.get_cmap("tab10")
    for k, name in enumerate(methods):
        r, c = divmod(k, 4)
        ax = fig.add_subplot(grid[1 + r, 3 * c : 3 * c + 3])
        leaves = next(l for n, cc, l in results if n == name and cc == plot_cap)
        for i, j in graph.edges():
            ax.plot(*zip(pos[i], pos[j]), color="0.88", lw=0.4, zorder=0)
        owner: dict[int, list[int]] = {}
        for li, leaf in enumerate(leaves):
            for cam in leaf:
                owner.setdefault(cam, []).append(li)
        for cam, lis in owner.items():
            ax.scatter(*pos[cam], color=cmap(lis[0] % 10), s=34, zorder=2,
                       edgecolors="k" if len(lis) > 1 else "none", linewidths=1.3)
        ax.set_title(f"{name}\ncap {plot_cap}, {len(leaves)} leaves", fontsize=10, color=colors[name])
        ax.set_aspect("equal")
        ax.set_xticks([])
        ax.set_yticks([])
    legend_ax = fig.add_subplot(grid[2, 9:12])
    legend_ax.axis("off")
    legend_ax.text(0, 0.5, "\n".join(methods) + "\n\nmaps: COLMAP GT camera centers (best-fit plane),\n"
                   "color = first leaf holding the camera,\nblack ring = camera in >1 leaf,\n"
                   "grey lines = verified view-graph edges", fontsize=10, va="center")
    fig.suptitle("gerrard-hall-100: #1174 recursive partitioners vs MERG3R split, same verified view graph (768 edges)",
                 fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_png, dpi=110)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--graph", required=True)
    parser.add_argument("--merg3r_dir", required=True)
    parser.add_argument("--caps", default="70,40,20")
    parser.add_argument("--native_sim", default="", help="optional .npy from merg3r_native_similarity.py")
    parser.add_argument("--out_dir", default="results")
    args = parser.parse_args()

    from gtsfm.graph_partitioner.recursive_metis_partitioner import RecursiveMetisPartitioner
    from gtsfm.graph_partitioner.recursive_weighted_mincut_partitioner import RecursiveWeightedMinCutPartitioner

    data = json.loads(Path(args.graph).read_text())
    edges = [(i, j) for i, j, _ in data["edges_i_j_inliers"]]
    weights = {(i, j): w for i, j, w in data["edges_i_j_inliers"]}
    graph = build_graph(edges, weights)
    n = data["num_images"]
    caps = [int(c) for c in args.caps.split(",")]

    most_similar_path = load_merg3r_path_solver(Path(args.merg3r_dir))
    paths = {"B MERG3R interleave (inlier sim)": [int(p) for p in most_similar_path(inlier_similarity(n, weights))]}
    if args.native_sim and Path(args.native_sim).exists():
        native = np.load(args.native_sim)
        paths["B' MERG3R interleave (DINOv2 sim)"] = [int(p) for p in most_similar_path(native)]
    for path in paths.values():
        assert sorted(path) == list(range(n)), "MERG3R path must visit every camera once"

    gtsfm_methods = [
        ("A1 rec. METIS", RecursiveMetisPartitioner, {}),
        ("A2 rec. weighted min-cut", RecursiveWeightedMinCutPartitioner, {}),
        ("A3 rec. METIS overlap-in-cuts", RecursiveMetisPartitioner, {"overlap_participates_in_cuts": True}),
        ("A4 rec. weighted min-cut 80/20", RecursiveWeightedMinCutPartitioner, {"max_part_fraction": 0.8}),
    ]
    results = []
    for cap in caps:
        for name, cls, kwargs in gtsfm_methods:
            results.append((name, cap, gtsfm_leaves(cls, edges, weights, cap, **kwargs)))
        for name, path in paths.items():
            results.append((name, cap, [set(s) for s in merg3r_split(path, cap, OVERLAP)]))
        ablation_path = paths["B MERG3R interleave (inlier sim)"]
        results.append(("C ablation: B path, no interleave", cap,
                        [set(s) for s in merg3r_split(ablation_path, cap, OVERLAP, "contiguous")]))

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    raw = {"merg3r_paths": paths, "partitions": []}
    for name, cap, leaves in results:
        m = compute_metrics(graph, leaves)
        row = {"cap": str(cap), **summary_row(name, m)}
        rows.append(row)
        raw["partitions"].append({"method": name, "cap": cap, "leaves": [sorted(l) for l in leaves],
                                  "components_per_leaf": list(m.components_per_leaf)})
        print(row)

    headers = list(rows[0].keys())
    table = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    table += ["| " + " | ".join(r[h] for h in headers) + " |" for r in rows]
    (out_dir / "partition_compare_leaves.json").write_text(json.dumps(raw, indent=1))

    xy = camera_xy(data.get("colmap_gt_centers", {}), data["image_filenames"])
    plot_cap = 40 if 40 in caps else min(caps)
    plot(results, graph, xy, out_dir / "partition_compare.png", plot_cap=plot_cap)

    findings = Path(__file__).with_name("FINDINGS.md")
    md = [
        "# gerrard-hall-100: #1174 recursive partitioners vs MERG3R split",
        "",
        "Generated by `scripts/partition_compare/run.sh` (do not edit by hand).",
        "",
        f"* View graph: {data['verified_edges']} verified edges / {data['retrieval_edges']} retrieved pairs, "
        f"{n} cameras, 1 connected component. GTSfM front end on branch `recursive-metis-partitioner` "
        "(CI gerrard-hall-100 settings: `unified` + `sift_brute_force`, NetVLAD+sequential retrieval "
        "with max_frame_lookahead=15, max_resolution=760). Saved as `results/gerrard_hall_100_view_graph.json`; "
        "every method partitions this same file. Edge weight = verified inlier count.",
        f"* Leaf caps: {', '.join(map(str, caps))}. 70 = the #1174 YAML presets `recursive_metis` / "
        "`recursive_weighted_mincut` (`max_cameras: 70`); 40 = the partitioner class default and the "
        "`*_80_20` presets; 20 = a deeper split. MERG3R `subset_size` = the same cap, `overlap` = 5 "
        "(its run.sh value), `overlap_cameras` = 5 for #1174.",
        "* Cap semantics differ: A1/A2/A4 cap the *native* cameras and then copy up to 5 boundary cameras "
        "per cut onto the leaves, so leaves can exceed the cap. A3, B, B' and C cap the whole leaf.",
        "",
        "Methods (#1174 partitioners get verified inlier counts as edge weights, as SceneOptimizer passes them):",
        "",
        "* **A1** `RecursiveMetisPartitioner` (#1174), overlap_cameras=5 (preset `recursive_metis`).",
        "* **A2** `RecursiveWeightedMinCutPartitioner` (#1174), overlap_cameras=5 (preset `recursive_weighted_mincut`).",
        "* **A3** A1 with `overlap_participates_in_cuts=True` (preset `recursive_metis_overlap`).",
        "* **A4** A2 with `max_part_fraction=0.8` (preset `recursive_weighted_mincut_80_20`).",
        "* **B** MERG3R `ShortestPath` split, `splitting_type=interleave`, overlap=5; similarity = verified inliers.",
        "* **B'** as B, with MERG3R's own DINOv2+MNN image similarity.",
        "* **C** ablation, not a MERG3R mode: B's shortest path cut into contiguous chunks (no interleave).",
        "",
        "## Table",
        "",
        *table,
        "",
        "## Metric definitions",
        "",
        "* **leaf size**: cameras in the leaf, including copied overlap cameras.",
        "* **adjacent leaf pair**: two leaves joined by at least one view-graph edge, or sharing a camera.",
        "* **shared cams per adjacent pair**: cameras present in both leaves (what a merge can anchor on).",
        "* **duplicated cams**: sum over cameras of (number of leaves containing it - 1).",
        "* **edges inside leaves**: view-graph edges with both cameras in a common leaf "
        "(an edge outside every leaf is never used by any leaf reconstruction). "
        "**inlier weight inside** is the same, weighted by verified inliers.",
        "* **connected leaves**: leaves whose induced view subgraph is a single connected component.",
        "",
        "Metrics are checked against hand-computed toy graphs in `test_partition_compare.py`.",
        "",
    ]
    if findings.exists():
        md += [findings.read_text().strip(), ""]
    md += ["![partition comparison](partition_compare.png)", ""]
    (out_dir / "partition_compare.md").write_text("\n".join(md))
    print("\n".join(table))


if __name__ == "__main__":
    main()
