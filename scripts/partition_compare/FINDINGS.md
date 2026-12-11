## What the numbers say (single scene, partition geometry only, no reconstructions run)

1. **A2 is A1 on this graph, at every cap.** At each node, Stoer–Wagner's global weighted min-cut
   peels off a single camera (99/1, then 49/1). The default ~50/50 balance guard rejects that cut, and the
   partitioner falls back to weighted METIS. So the `recursive_weighted_mincut` preset gives exactly the
   `recursive_metis` leaves here. Only the 80/20 guard (A4) lets min-cut pick different cuts.
2. **Edges kept inside leaves:** every #1174 variant keeps 95.7–100% of verified edges inside some leaf at
   every cap. MERG3R interleave keeps 95.7% at cap 70, 45% at cap 40 and 17% at cap 20, and at cap 20
   none of its 7 leaves is connected (up to 6 components). The ablation C uses the same shortest path cut
   into contiguous chunks and keeps 94% / 85%. So the loss comes from interleaving, not from the path
   ordering. By design, interleave stripes each subset around the whole loop (see the maps). That suits
   MERG3R's feed-forward models (π3/VGGT), which don't need verified pairwise matches. On a SIFT view graph
   it leaves sparse, mostly disconnected samples. At cap 70, `floor(100/70) = 1`, so interleave does nothing
   and B = C.
3. **Swapping the similarity doesn't change this.** B' (MERG3R's own DINOv2+MNN similarity) tracks B
   within 3.5 points of edge share at every cap.
4. **Shared cameras:** MERG3R shares exactly `overlap` = 5 cameras between consecutive subsets.
   Non-consecutive subsets that still share view-graph edges share 0. #1174 copies 5 each way across every
   cut, so siblings share 10. Leaves that are adjacent only across a higher-level cut share 0–6.
5. **Connectivity:** A1/A2 leave one disconnected leaf (2 components) at caps 40 and 20. A3 (overlap
   joins later cuts) fixes this at 40 but not at 20 (10/13 connected). A4 (min-cut 80/20) is connected at
   every cap.
6. **Cap semantics:** A1/A2/A4 add the copied cameras after cutting, so their leaves can exceed the cap
   (at cap 20: A1/A2 up to 23, A4 up to 28). A3 and MERG3R count the overlap toward the cap.

## Caveats

* One scene and one front-end run, with retrieval-limited candidates (NetVLAD top-5 plus sequential
  lookahead 15, so 1401 pairs, not all 4950). This compares partition structure only; it measures no
  reconstruction accuracy.
* MERG3R adaptation: its split logic (`ShortestPath.split`, interleave branch and the small-tail rebalance)
  is ported line-for-line. Its Hamiltonian-path solver is imported unmodified from a pinned read-only clone
  (GA seeded 42 inside MERG3R). Its default similarity uses gated DINOv3 weights, so B uses verified-inlier
  similarity (same graph as A) and B' uses MERG3R's documented public DINOv2 fallback with alpha=0.8.
* MERG3R is CC BY-NC 4.0. The ported split carries attribution in `compare_partitions.py`.
