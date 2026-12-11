"""Sanity tests: metrics on toy graphs with hand-computed answers, and the MERG3R split port.

Run from scripts/partition_compare:  python -m pytest -q -o addopts="" test_partition_compare.py
(run.sh does this before every comparison.)
"""

from compare_partitions import merg3r_split
from partition_metrics import build_graph, compute_metrics


def two_cliques():
    """K5 on {0..4}, K5 on {5..9}, one bridge 4-5 (weight 1); clique edges weight 10. 21 edges."""
    edges, weights = [], {}
    for block in (range(0, 5), range(5, 10)):
        for a in block:
            for b in block:
                if a < b:
                    edges.append((a, b))
                    weights[(a, b)] = 10
    edges.append((4, 5))
    weights[(4, 5)] = 1
    return build_graph(edges, weights)


def test_natural_split():
    m = compute_metrics(two_cliques(), [set(range(5)), set(range(5, 10))])
    assert m.num_leaves == 2 and m.leaf_sizes == (5, 5)
    assert (m.edges_inside, m.edges_total) == (20, 21)
    assert m.weight_inside == 200 and m.weight_total == 201
    assert m.adjacent_pairs == 1 and m.shared_per_adjacent_pair == (0,) and m.adjacent_pairs_with_no_shared == 1
    assert m.leaves_connected == 2 and m.duplicated_cameras == 0 and m.covered_cameras == 10


def test_overlap_split_keeps_bridge():
    m = compute_metrics(two_cliques(), [set(range(6)), set(range(4, 10))])
    assert m.edges_inside == 21 and m.shared_per_adjacent_pair == (2,) and m.duplicated_cameras == 2
    assert m.leaves_connected == 2


def test_interleaved_split_is_disconnected():
    # Path 0-1-2-...-9; leaves of even / odd cameras have no internal edges at all.
    g = build_graph([(i, i + 1) for i in range(9)])
    m = compute_metrics(g, [set(range(0, 10, 2)), set(range(1, 10, 2))])
    assert m.edges_inside == 0 and m.leaves_connected == 0 and m.components_per_leaf == (5, 5)
    assert m.adjacent_pairs == 1 and m.shared_per_adjacent_pair == (0,)


def test_nonadjacent_leaves_not_counted():
    g = build_graph([(0, 1), (1, 2), (2, 3), (3, 4), (4, 5)])
    m = compute_metrics(g, [{0, 1}, {2, 3}, {4, 5}])
    assert m.adjacent_pairs == 2  # (0,1) and (1,2); leaves 0 and 2 never touch
    assert m.edges_inside == 3


def test_merg3r_split_matches_hand_trace():
    path = list(range(20))
    # floor(20/8)=2 interleaved runs: evens then odds.
    subsets = merg3r_split(path, max_images=8, overlap=2)
    order = list(range(0, 20, 2)) + list(range(1, 20, 2))
    assert subsets[0] == order[0:8]
    assert subsets[1] == order[6:14]
    assert subsets[2] == order[12:20]
    assert all(len(s) <= 8 for s in subsets)
    for a, b in zip(subsets, subsets[1:]):
        assert len(set(a) & set(b)) == 2
    assert set().union(*map(set, subsets)) == set(path)


def test_merg3r_split_rebalances_small_tail():
    subsets = merg3r_split(list(range(11)), max_images=8, overlap=2, splitting_type="contiguous")
    # Raw split: [0..7], [6..10] (5 < 0.5*8? no) -> unchanged.
    assert subsets == [list(range(8)), list(range(6, 11))]
    subsets = merg3r_split(list(range(10)), max_images=8, overlap=2, splitting_type="contiguous")
    # Raw: [0..7], [6..9] (4 >= 4) -> unchanged; loop stops because 6+2>=10.
    assert subsets == [list(range(8)), list(range(6, 10))]
    subsets = merg3r_split(list(range(9)), max_images=8, overlap=1, splitting_type="contiguous")
    # Raw: [0..7], [7,8] (2 < 4) -> combined 0..8, split at (9+1)//2=5: [0..4], [4..8].
    assert subsets == [list(range(5)), list(range(4, 9))]


def test_gtsfm_adapter_cuts_the_bridge_and_copies_boundary():
    from compare_partitions import gtsfm_leaves
    from gtsfm.graph_partitioner.recursive_metis_partitioner import RecursiveMetisPartitioner
    from gtsfm.graph_partitioner.recursive_weighted_mincut_partitioner import RecursiveWeightedMinCutPartitioner

    g = two_cliques()
    edges = list(g.edges())
    weights = {(i, j): d["weight"] for i, j, d in g.edges(data=True)}
    for cls in (RecursiveMetisPartitioner, RecursiveWeightedMinCutPartitioner):
        leaves = sorted(gtsfm_leaves(cls, edges, weights, cap=5), key=min)
        # Cut lands on the weak bridge; only 4 and 5 touch the cut, so only they are copied.
        assert leaves == [{0, 1, 2, 3, 4, 5}, {4, 5, 6, 7, 8, 9}]
        m = compute_metrics(g, leaves)
        assert m.edges_inside == 21 and m.shared_per_adjacent_pair == (2,) and m.leaves_connected == 2
