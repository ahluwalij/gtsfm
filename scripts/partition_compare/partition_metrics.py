"""Method-neutral metrics for comparing camera partitions of one view graph.

A partition is a list of leaves; each leaf is a set of camera indices. Leaves may
overlap (shared cameras). All metrics are computed against the same weighted,
undirected view graph so the two partitioners are scored identically.
"""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from statistics import median
from typing import Iterable, Mapping, Sequence

import networkx as nx

Edge = tuple[int, int]


def build_graph(edges: Iterable[Edge], weights: Mapping[Edge, int] | None = None) -> nx.Graph:
    """Undirected view graph; edge attribute ``weight`` defaults to 1."""
    graph = nx.Graph()
    for i, j in edges:
        i, j = (i, j) if i < j else (j, i)
        w = 1 if weights is None else int(weights.get((i, j), weights.get((j, i), 1)))
        graph.add_edge(i, j, weight=w)
    return graph


@dataclass(frozen=True)
class PartitionMetrics:
    num_leaves: int
    leaf_sizes: tuple[int, ...]
    covered_cameras: int
    total_cameras: int
    duplicated_cameras: int  # sum over cameras of (#leaves containing it - 1)
    adjacent_pairs: int  # leaf pairs joined by >= 1 view-graph edge or >= 1 shared camera
    shared_per_adjacent_pair: tuple[int, ...]
    adjacent_pairs_with_no_shared: int
    edges_inside: int
    edges_total: int
    weight_inside: int
    weight_total: int
    leaves_connected: int
    components_per_leaf: tuple[int, ...]

    @property
    def edge_share_inside(self) -> float:
        return self.edges_inside / self.edges_total if self.edges_total else 0.0

    @property
    def weight_share_inside(self) -> float:
        return self.weight_inside / self.weight_total if self.weight_total else 0.0


def _min_med_max(values: Sequence[int]) -> tuple[int, float, int]:
    if not values:
        return (0, 0.0, 0)
    return (min(values), float(median(values)), max(values))


def compute_metrics(graph: nx.Graph, leaves: Sequence[set[int]]) -> PartitionMetrics:
    """Score ``leaves`` against ``graph``.

    * edge inside: both endpoints belong to at least one common leaf.
    * adjacent leaves: a view-graph edge links them (endpoint in each) or they share a camera.
    * connected leaf: the view-graph subgraph induced by the leaf's cameras is connected.
    """
    leaves = [set(leaf) for leaf in leaves]
    membership: dict[int, set[int]] = {}
    for idx, leaf in enumerate(leaves):
        for cam in leaf:
            membership.setdefault(cam, set()).add(idx)

    edges_inside = weight_inside = weight_total = 0
    linked_pairs: set[tuple[int, int]] = set()
    for i, j, data in graph.edges(data=True):
        w = int(data.get("weight", 1))
        weight_total += w
        mi, mj = membership.get(i, set()), membership.get(j, set())
        if mi & mj:
            edges_inside += 1
            weight_inside += w
        for a in mi:
            for b in mj:
                if a != b:
                    linked_pairs.add((min(a, b), max(a, b)))

    shared: list[int] = []
    adjacent = 0
    no_shared = 0
    for a, b in combinations(range(len(leaves)), 2):
        common = len(leaves[a] & leaves[b])
        if common or (a, b) in linked_pairs:
            adjacent += 1
            shared.append(common)
            if common == 0:
                no_shared += 1

    components = []
    for leaf in leaves:
        sub = graph.subgraph(leaf).copy()
        sub.add_nodes_from(leaf)  # isolated cameras still count as their own component
        components.append(nx.number_connected_components(sub) if leaf else 0)

    return PartitionMetrics(
        num_leaves=len(leaves),
        leaf_sizes=tuple(len(leaf) for leaf in leaves),
        covered_cameras=len(membership),
        total_cameras=graph.number_of_nodes(),
        duplicated_cameras=sum(len(m) - 1 for m in membership.values()),
        adjacent_pairs=adjacent,
        shared_per_adjacent_pair=tuple(shared),
        adjacent_pairs_with_no_shared=no_shared,
        edges_inside=edges_inside,
        edges_total=graph.number_of_edges(),
        weight_inside=weight_inside,
        weight_total=weight_total,
        leaves_connected=sum(1 for c in components if c == 1),
        components_per_leaf=tuple(components),
    )


def summary_row(name: str, m: PartitionMetrics) -> dict[str, str]:
    smin, smed, smax = _min_med_max(m.leaf_sizes)
    omin, omed, omax = _min_med_max(m.shared_per_adjacent_pair)
    return {
        "method": name,
        "leaves": str(m.num_leaves),
        "leaf size min/med/max": f"{smin} / {smed:g} / {smax}",
        "adjacent leaf pairs": str(m.adjacent_pairs),
        "shared cams per adjacent pair min/med/max": f"{omin} / {omed:g} / {omax}",
        "adjacent pairs sharing 0 cams": str(m.adjacent_pairs_with_no_shared),
        "duplicated cams": str(m.duplicated_cameras),
        "edges inside leaves": f"{m.edges_inside}/{m.edges_total} ({100 * m.edge_share_inside:.1f}%)",
        "inlier weight inside leaves": f"{100 * m.weight_share_inside:.1f}%",
        "connected leaves": f"{m.leaves_connected}/{m.num_leaves}"
        + ("" if m.leaves_connected == m.num_leaves else f" (max {max(m.components_per_leaf)} comps)"),
        "cams covered": f"{m.covered_cameras}/{m.total_cameras}",
    }
