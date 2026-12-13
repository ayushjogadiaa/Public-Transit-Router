import pytest

from src.routing.dijkstra import shortest_times
from src.routing.graph import Graph


def _build_graph(tmp_path, stops: list[str], edges: list[tuple[str, str, str, float]]) -> Graph:
    stops_csv = tmp_path / "stops.csv"
    edges_csv = tmp_path / "edges.csv"

    stop_lines = ["stop_id,stop_name,stop_lat,stop_lon"] + [
        f"{s},Stop {s},19.0,73.0" for s in stops
    ]
    edge_lines = ["from_stop,to_stop,route_id,weight_s,n_samples"] + [
        f"{u},{v},{r},{w},1" for u, v, r, w in edges
    ]

    stops_csv.write_text("\n".join(stop_lines) + "\n", encoding="utf-8")
    edges_csv.write_text("\n".join(edge_lines) + "\n", encoding="utf-8")
    return Graph.from_csv(stops_csv, edges_csv)


def _practice_graph(tmp_path) -> Graph:
    return _build_graph(
        tmp_path,
        stops=["S", "A", "B", "C", "T"],
        edges=[
            ("S", "A", "R1", 2),
            ("S", "B", "R1", 6),
            ("A", "B", "R1", 3),
            ("A", "C", "R1", 7),
            ("B", "C", "R1", 1),
            ("B", "T", "R1", 5),
            ("C", "T", "R1", 2),
        ],
    )


def test_practice_graph_all_distances(tmp_path):
    g = _practice_graph(tmp_path)
    assert shortest_times(g, "S") == {"S": 0, "A": 2, "B": 5, "C": 6, "T": 8}


def test_practice_graph_with_target(tmp_path):
    g = _practice_graph(tmp_path)
    dist = shortest_times(g, "S", target="T")
    assert dist["T"] == 8


def test_unreachable_stop_not_in_result(tmp_path):
    g = _build_graph(
        tmp_path,
        stops=["S", "A", "U"],
        edges=[("S", "A", "R1", 5)],
    )
    dist = shortest_times(g, "S")
    assert dist == {"S": 0, "A": 5}
    assert "U" not in dist


def test_parallel_routes_picks_smaller_weight(tmp_path):
    g = _build_graph(
        tmp_path,
        stops=["A", "B"],
        edges=[("A", "B", "R1", 120), ("A", "B", "R2", 150)],
    )
    assert shortest_times(g, "A") == {"A": 0, "B": 120}


def test_unknown_start_raises_value_error(tmp_path):
    g = _build_graph(tmp_path, stops=["A", "B"], edges=[("A", "B", "R1", 10)])
    with pytest.raises(ValueError):
        shortest_times(g, "Z")


def test_max_time_none_matches_unrestricted(tmp_path):
    g = _practice_graph(tmp_path)
    assert shortest_times(g, "S", max_time_s=None) == shortest_times(g, "S")


def test_max_time_property_filter(tmp_path):
    g = _practice_graph(tmp_path)
    full = shortest_times(g, "S")
    assert shortest_times(g, "S", max_time_s=6) == {
        stop: t for stop, t in full.items() if t <= 6
    }


def test_max_time_zero(tmp_path):
    g = _practice_graph(tmp_path)
    assert shortest_times(g, "S", max_time_s=0) == {"S": 0}


def test_max_time_six_excludes_t(tmp_path):
    g = _practice_graph(tmp_path)
    assert "T" not in shortest_times(g, "S", max_time_s=6)
