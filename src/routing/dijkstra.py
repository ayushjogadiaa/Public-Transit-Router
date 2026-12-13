"""Shortest-time Dijkstra search and path reconstruction over a static transit Graph."""

import heapq
from typing import NamedTuple

from src.routing.graph import Graph


class Leg(NamedTuple):
    """One directed transit segment along a reconstructed path."""

    from_stop: str
    to_stop: str
    route_id: str
    seconds: float


def _run_dijkstra(
    graph: Graph,
    start: str,
    target: str | None = None,
    max_time_s: float | None = None,
) -> tuple[dict[str, float], dict[str, tuple[str, str, float]]]:
    """Run Dijkstra from start and return (dist, prev) dictionaries."""
    if not graph.has_stop(start):
        raise ValueError(f"Start stop {start!r} not found in graph.")

    dist: dict[str, float] = {start: 0.0}
    prev: dict[str, tuple[str, str, float]] = {}
    heap: list[tuple[float, str]] = [(0.0, start)]

    while heap:
        t, stop = heapq.heappop(heap)
        # Skip outdated heap entries superseded by a shorter path already in dist.
        if t > dist[stop]:
            continue
        if stop == target:
            break
        for edge in graph.neighbors(stop):
            new = t + edge.weight_s
            if max_time_s is not None and new > max_time_s:
                continue
            if edge.to_stop not in dist or new < dist[edge.to_stop]:
                dist[edge.to_stop] = new
                prev[edge.to_stop] = (stop, edge.route_id, edge.weight_s)
                heapq.heappush(heap, (new, edge.to_stop))

    return dist, prev


def shortest_times(
    graph: Graph,
    start: str,
    target: str | None = None,
    max_time_s: float | None = None,
) -> dict[str, float]:
    """Return shortest travel times in seconds from start to all reached stops.

    If max_time_s is given, ignore paths whose total travel time exceeds max_time_s.
    """
    dist, _ = _run_dijkstra(graph, start, target, max_time_s)
    return dist


def shortest_path(
    graph: Graph,
    start: str,
    target: str,
    max_time_s: float | None = None,
) -> tuple[float, list[Leg]] | None:
    """Return (total_seconds, legs) for the fastest path from start to target, or None."""
    dist, prev = _run_dijkstra(graph, start, target, max_time_s)
    if target not in dist:
        return None
    if target == start:
        return (0.0, [])

    legs: list[Leg] = []
    cur = target
    while cur != start:
        from_stop, route_id, weight_s = prev[cur]
        legs.append(Leg(from_stop, cur, route_id, weight_s))
        cur = from_stop
    legs.reverse()
    return (dist[target], legs)


def count_transfers(legs: list[Leg]) -> int:
    """Return how many times route_id changes between consecutive legs."""
    transfers = 0
    for i in range(1, len(legs)):
        if legs[i].route_id != legs[i - 1].route_id:
            transfers += 1
    return transfers
