"""Shortest-time Dijkstra search and path reconstruction over a static transit Graph."""

import heapq
import itertools
from typing import NamedTuple

from src.routing.costs import transfer_cost
from src.routing.graph import Graph

State = tuple[str, str | None]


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
    penalty_s: float = 0.0,
) -> tuple[dict[State, float], dict[State, tuple[State, str, float]], State | None]:
    """Run state-space Dijkstra from (start, None) and return (dist, prev, end_state)."""
    if penalty_s < 0:
        raise ValueError(f"penalty_s must be non-negative, got {penalty_s}.")
    if not graph.has_stop(start):
        raise ValueError(f"Start stop {start!r} not found in graph.")

    start_state: State = (start, None)
    dist: dict[State, float] = {start_state: 0.0}
    prev: dict[State, tuple[State, str, float]] = {}
    end_state: State | None = None
    counter = itertools.count()
    heap: list[tuple[float, int, str, str | None]] = [(0.0, next(counter), start, None)]

    while heap:
        t, _, stop, route = heapq.heappop(heap)
        state: State = (stop, route)
        # Skip outdated heap entries superseded by a shorter path already in dist.
        if t > dist[state]:
            continue
        if stop == target:
            end_state = state
            break
        for edge in graph.neighbors(stop):
            new = t + edge.weight_s + transfer_cost(route, edge.route_id, penalty_s)
            if max_time_s is not None and new > max_time_s:
                continue
            next_state: State = (edge.to_stop, edge.route_id)
            if next_state not in dist or new < dist[next_state]:
                dist[next_state] = new
                prev[next_state] = (state, edge.route_id, edge.weight_s)
                heapq.heappush(heap, (new, next(counter), edge.to_stop, edge.route_id))

    return dist, prev, end_state


def shortest_times(
    graph: Graph,
    start: str,
    target: str | None = None,
    max_time_s: float | None = None,
    penalty_s: float = 0.0,
) -> dict[str, float]:
    """Return shortest travel times in seconds from start to all reached stops.

    If max_time_s is given, ignore paths whose total cost exceeds max_time_s.
    """
    dist, _, _ = _run_dijkstra(graph, start, target, max_time_s, penalty_s)
    times: dict[str, float] = {}
    for (stop, _), t in dist.items():
        if stop not in times or t < times[stop]:
            times[stop] = t
    return times


def shortest_path(
    graph: Graph,
    start: str,
    target: str,
    max_time_s: float | None = None,
    penalty_s: float = 0.0,
) -> tuple[float, list[Leg]] | None:
    """Return (total_seconds, legs) for the best path from start to target, or None.

    With penalty_s > 0, total_seconds includes transfer penalties and can exceed
    the sum of leg seconds (which stay road times only).
    """
    dist, prev, end_state = _run_dijkstra(graph, start, target, max_time_s, penalty_s)
    if end_state is None:
        return None
    if target == start:
        return (0.0, [])

    start_state: State = (start, None)
    legs: list[Leg] = []
    cur = end_state
    while cur != start_state:
        prev_state, route_id, weight_s = prev[cur]
        legs.append(Leg(prev_state[0], cur[0], route_id, weight_s))
        cur = prev_state
    legs.reverse()
    return (dist[end_state], legs)


def count_transfers(legs: list[Leg]) -> int:
    """Return how many times route_id changes between consecutive legs."""
    transfers = 0
    for i in range(1, len(legs)):
        if legs[i].route_id != legs[i - 1].route_id:
            transfers += 1
    return transfers
