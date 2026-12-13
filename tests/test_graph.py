from src.routing.graph import Edge, Graph


def test_graph_from_csv(tmp_path):
    stops_csv = tmp_path / "stops.csv"
    edges_csv = tmp_path / "edges.csv"

    stops_csv.write_text(
        "stop_id,stop_name,stop_lat,stop_lon\n"
        "A,Stop A,19.0,73.0\n"
        "B,Stop B,19.1,73.1\n"
        "C,Stop C,19.2,73.2\n",
        encoding="utf-8",
    )
    edges_csv.write_text(
        "from_stop,to_stop,route_id,weight_s,n_samples\n"
        "A,B,83,120,5\n"
        "A,B,120,150,3\n"
        "A,C,83,300,2\n"
        "B,C,83,90,4\n",
        encoding="utf-8",
    )

    g = Graph.from_csv(stops_csv, edges_csv)

    neighbors_a = g.neighbors("A")
    assert len(neighbors_a) == 3
    assert Edge("B", "83", 120.0) in neighbors_a
    assert Edge("B", "120", 150.0) in neighbors_a
    assert Edge("C", "83", 300.0) in neighbors_a

    assert g.neighbors("C") == []
    assert all(edge.to_stop != "A" for edge in g.neighbors("B"))

    assert g.has_stop("C") is True
    assert g.has_stop("Z") is False

    assert g.edge_count() == 4
    assert g.stop_count() == 3
