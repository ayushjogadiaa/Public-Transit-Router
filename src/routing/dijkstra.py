"""Shortest-time Dijkstra search over a static transit Graph."""

import heapq

from src.routing.graph import Graph


def shortest_times(
    graph: Graph,
    start: str,
    target: str | None = None,
    max_time_s: float | None = None,
) -> dict[str, float]:
    """Return shortest travel times in seconds from start to all reached stops.

    If max_time_s is given, ignore paths whose total travel time exceeds max_time_s.
    """
    if not graph.has_stop(start):
        raise ValueError(f"Start stop {start!r} not found in graph.")

    dist: dict[str, float] = {start: 0.0}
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
                heapq.heappush(heap, (new, edge.to_stop))

    return dist
