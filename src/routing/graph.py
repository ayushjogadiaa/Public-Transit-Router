"""Static directed transit graph loaded from processed stops and edges CSVs."""

from __future__ import annotations

from pathlib import Path
from typing import NamedTuple
import pandas as pd


class Edge(NamedTuple):
    """A directed transit edge from one stop to the next on a specific route."""

    to_stop: str
    route_id: str
    weight_s: float


class Graph:
    """Directed adjacency-list representation of a static transit network."""

    def __init__(self) -> None:
        """Initialize an empty adjacency dictionary."""
        self._adj: dict[str, list[Edge]] = {}

    @classmethod
    def from_csv(cls, stops_path: str | Path, edges_path: str | Path) -> "Graph":
        """Load stops and directed edges from CSV files into a Graph."""
        stops_df = pd.read_csv(stops_path, dtype={"stop_id": str})
        edges_df = pd.read_csv(
            edges_path,
            dtype={"from_stop": str, "to_stop": str, "route_id": str},
        )

        graph = cls()
        for stop_id in stops_df["stop_id"]:
            graph._adj[stop_id] = []

        for row in edges_df.itertuples(index=False):
            graph._adj[row.from_stop].append(
                Edge(to_stop=row.to_stop, route_id=row.route_id, weight_s=float(row.weight_s))
            )

        return graph

    def has_stop(self, stop_id: str) -> bool:
        """Return whether stop_id exists in the graph."""
        return stop_id in self._adj

    def neighbors(self, stop_id: str) -> list[Edge]:
        """Return outgoing edges from stop_id."""
        return self._adj[stop_id]

    def edge_count(self) -> int:
        """Return total number of directed edges in the graph."""
        return sum(len(edges) for edges in self._adj.values())

    def stop_count(self) -> int:
        """Return total number of stops in the graph."""
        return len(self._adj)
