import pytest

from src.routing.dijkstra import count_transfers, shortest_path, shortest_times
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


def _graph_a(tmp_path) -> Graph:
    return _build_graph(
        tmp_path,
        stops=["S", "X", "T"],
        edges=[
            ("S", "X", "R1", 100),
            ("S", "X", "R2", 110),
            ("X", "T", "R2", 50),
        ],
    )


def _graph_b(tmp_path) -> Graph:
    return _build_graph(
        tmp_path,
        stops=["S", "X", "T"],
        edges=[
            ("S", "X", "R1", 100),
            ("X", "T", "R2", 50),
        ],
    )


def _graph_c(tmp_path) -> Graph:
    return _build_graph(
        tmp_path,
        stops=["S", "M", "T"],
        edges=[
            ("S", "M", "R1", 100),
            ("M", "T", "R2", 100),
            ("S", "T", "R3", 230),
        ],
    )


def test_graph_a_penalty_60_stays_on_r2(tmp_path):
    g = _graph_a(tmp_path)
    result = shortest_path(g, "S", "T", penalty_s=60)
    assert result is not None
    total, legs = result
    assert total == 160
    assert [leg.route_id for leg in legs] == ["R2", "R2"]
    assert count_transfers(legs) == 0


def test_graph_a_penalty_0_uses_r1_then_r2(tmp_path):
    g = _graph_a(tmp_path)
    result = shortest_path(g, "S", "T", penalty_s=0)
    assert result is not None
    total, legs = result
    assert total == 150
    assert [leg.route_id for leg in legs] == ["R1", "R2"]
    assert count_transfers(legs) == 1


def test_graph_a_penalty_1000_stays_on_r2(tmp_path):
    g = _graph_a(tmp_path)
    result = shortest_path(g, "S", "T", penalty_s=1000)
    assert result is not None
    total, legs = result
    assert total == 160
    assert [leg.route_id for leg in legs] == ["R2", "R2"]
    assert count_transfers(legs) == 0


def test_graph_a_shortest_times_penalty_60(tmp_path):
    g = _graph_a(tmp_path)
    times = shortest_times(g, "S", penalty_s=60)
    assert times["X"] == 100
    assert times["T"] == 160


def test_graph_a_max_time_excludes_penalized_path(tmp_path):
    g = _graph_a(tmp_path)
    assert shortest_path(g, "S", "T", max_time_s=150, penalty_s=60) is None


def test_graph_b_forced_transfer(tmp_path):
    g = _graph_b(tmp_path)
    result = shortest_path(g, "S", "T", penalty_s=60)
    assert result is not None
    total, legs = result
    assert total == 210
    assert count_transfers(legs) == 1
    assert sum(leg.seconds for leg in legs) == 150


def test_graph_c_penalty_0_via_m(tmp_path):
    g = _graph_c(tmp_path)
    result = shortest_path(g, "S", "T", penalty_s=0)
    assert result is not None
    total, legs = result
    assert total == 200
    assert [leg.from_stop for leg in legs] == ["S", "M"]
    assert count_transfers(legs) == 1


def test_graph_c_penalty_60_direct_r3(tmp_path):
    g = _graph_c(tmp_path)
    result = shortest_path(g, "S", "T", penalty_s=60)
    assert result is not None
    total, legs = result
    assert total == 230
    assert [leg.route_id for leg in legs] == ["R3"]
    assert count_transfers(legs) == 0


def test_first_boarding_is_free(tmp_path):
    g = _build_graph(tmp_path, stops=["S", "A"], edges=[("S", "A", "R1", 120)])
    result = shortest_path(g, "S", "A", penalty_s=1000)
    assert result is not None
    total, legs = result
    assert total == 120
    assert sum(leg.seconds for leg in legs) == 120


def test_negative_penalty_raises_value_error(tmp_path):
    g = _build_graph(tmp_path, stops=["S", "A"], edges=[("S", "A", "R1", 120)])
    with pytest.raises(ValueError):
        shortest_times(g, "S", penalty_s=-1)
    with pytest.raises(ValueError):
        shortest_path(g, "S", "A", penalty_s=-1)
