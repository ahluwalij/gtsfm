#!/usr/bin/env bash
# Reproduce results/partition_compare.{md,png} with one command, from the repo root:
#     bash scripts/partition_compare/run.sh
# CPU only. Needs the gtsfm Python env (this branch) and libmetis (conda env, or apt libmetis-dev).
#   * MERG3R is cloned read-only at a pinned commit into $WORK (default /tmp/partition_compare).
#   * The verified view graph is reused from results/gerrard_hall_100_view_graph.json.
#     REBUILD_GRAPH=1 re-runs the GTSfM front end (downloads gerrard-hall-100, ~1 GB, ~25 min on 2 workers).
#   * MERG3R's DINOv2 similarity is reused from results/merg3r_dinov2_sim.npy; REBUILD_SIM=1 recomputes it.
set -euo pipefail
ROOT="$(git rev-parse --show-toplevel)"
cd "$ROOT"
HERE="$ROOT/scripts/partition_compare"
WORK="${WORK:-/tmp/partition_compare}"
MERG3R_COMMIT=66c4b7077f2f6e434724bf8e4f40c29fc7585a60
mkdir -p "$WORK" results

if [[ ! -d "$WORK/MERG3R/.git" ]]; then
  git clone -q https://github.com/LeoChengKX/MERG3R.git "$WORK/MERG3R"
fi
git -C "$WORK/MERG3R" checkout -q "$MERG3R_COMMIT"

GRAPH=results/gerrard_hall_100_view_graph.json
if [[ ! -f "$GRAPH" || "${REBUILD_GRAPH:-0}" == 1 || "${REBUILD_SIM:-0}" == 1 ]]; then
  [[ -d benchmarks/gerrard-hall/images ]] || bash .github/scripts/download_single_benchmark.sh gerrard-hall-100 wget
fi
if [[ ! -f "$GRAPH" || "${REBUILD_GRAPH:-0}" == 1 ]]; then
  (cd "$HERE" && python build_view_graph.py --dataset_dir "$ROOT/benchmarks/gerrard-hall/sparse" \
      --images_dir "$ROOT/benchmarks/gerrard-hall/images" --out "$ROOT/$GRAPH" --num_workers 2)
fi
SIM=results/merg3r_dinov2_sim.npy
if [[ ! -f "$SIM" || "${REBUILD_SIM:-0}" == 1 ]]; then
  (cd "$HERE" && python merg3r_native_similarity.py --merg3r_dir "$WORK/MERG3R" \
      --images_dir "$ROOT/benchmarks/gerrard-hall/images" --graph "$ROOT/$GRAPH" --out "$ROOT/$SIM")
fi

cd "$HERE"
python -m pytest -q -o addopts="" test_partition_compare.py
python compare_partitions.py --graph "$ROOT/$GRAPH" --merg3r_dir "$WORK/MERG3R" \
    --native_sim "$ROOT/$SIM" --caps 70,40,20 --out_dir "$ROOT/results"
