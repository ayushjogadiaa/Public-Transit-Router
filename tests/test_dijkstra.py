import pytest

from src.routing.dijkstra import Leg, count_transfers, shortest_path, shortest_times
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


def test_shortest_path_practice_graph(tmp_path):
    g = _practice_graph(tmp_path)
    result = shortest_path(g, "S", "T")
    assert result is not None
    total, legs = result
    assert total == 8
    stops = [legs[0].from_stop] + [leg.to_stop for leg in legs]
    assert stops == ["S", "A", "B", "C", "T"]


def test_shortest_path_leg_chaining(tmp_path):
    g = _practice_graph(tmp_path)
    result = shortest_path(g, "S", "T")
    assert result is not None
    total, legs = result
    assert legs[0].from_stop == "S"
    assert legs[-1].to_stop == "T"
    for i in range(len(legs) - 1):
        assert legs[i].to_stop == legs[i + 1].from_stop
    assert sum(leg.seconds for leg in legs) == total


def test_shortest_path_picks_faster_route_id(tmp_path):
    g = _build_graph(
        tmp_path,
        stops=["A", "B"],
        edges=[("A", "B", "R1", 120), ("A", "B", "R2", 150)],
    )
    result = shortest_path(g, "A", "B")
    assert result == (120.0, [Leg("A", "B", "R1", 120.0)])


def test_shortest_path_unreachable_returns_none(tmp_path):
    g = _build_graph(
        tmp_path,
        stops=["S", "A", "U"],
        edges=[("S", "A", "R1", 5)],
    )
    assert shortest_path(g, "S", "U") is None


def test_shortest_path_same_stop(tmp_path):
    g = _build_graph(tmp_path, stops=["A", "B"], edges=[("A", "B", "R1", 10)])
    assert shortest_path(g, "A", "A") == (0.0, [])


def test_shortest_path_respects_max_time(tmp_path):
    g = _practice_graph(tmp_path)
    assert shortest_path(g, "S", "T", max_time_s=6) is None


def _legs_for_routes(routes: list[str]) -> list[Leg]:
    return [Leg(f"S{i}", f"S{i + 1}", r, 60.0) for i, r in enumerate(routes)]


def test_count_transfers_empty_and_single():
    assert count_transfers([]) == 0
    assert count_transfers(_legs_for_routes(["R1"])) == 0


def test_count_transfers_same_route():
    assert count_transfers(_legs_for_routes(["R1", "R1", "R1"])) == 0


def test_count_transfers_switch_back_counts():
    assert count_transfers(_legs_for_routes(["R1", "R2", "R1"])) == 2


def test_count_transfers_grouped_routes():
    assert count_transfers(_legs_for_routes(["R1", "R1", "R2", "R2", "R3"])) == 2


def test_count_transfers_real_sequence():
    assert count_transfers(_legs_for_routes(["3963", "4280", "4280", "5685", "6376"])) == 3
