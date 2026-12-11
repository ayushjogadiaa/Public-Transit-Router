import math
import pandas as pd

from src.data.build_graph import (
    aggregate_edges,
    build_edge_samples,
    gtfs_time_to_seconds,
)


def test_gtfs_time_to_seconds():
    assert gtfs_time_to_seconds("25:10:00") == 90600
    assert gtfs_time_to_seconds("00:00:00") == 0
    assert math.isnan(gtfs_time_to_seconds(""))
    assert math.isnan(gtfs_time_to_seconds(None))
    assert math.isnan(gtfs_time_to_seconds(float("nan")))


def test_consecutive_rows_different_trips_no_edge():
    st = pd.DataFrame(
        {
            "trip_id": ["T1", "T2"],
            "route_id": ["R1", "R1"],
            "stop_id": ["S1", "S2"],
            "stop_sequence": [1, 1],
            "arrival_time": ["08:00:00", "08:05:00"],
            "departure_time": ["08:00:00", "08:05:00"],
        }
    )
    samples = build_edge_samples(st)
    assert samples.empty


def test_negative_sample_dropped_before_median():
    samples = pd.DataFrame(
        {
            "from_stop": ["A", "A", "A"],
            "to_stop": ["B", "B", "B"],
            "route_id": ["R1", "R1", "R1"],
            "trip_id": ["T1", "T2", "T3"],
            "seconds": [-60.0, 40.0, 60.0],
        }
    )
    edges = aggregate_edges(samples, floor_s=30)
    assert len(edges) == 1
    assert edges.loc[0, "weight_s"] == 50.0
    assert edges.loc[0, "n_samples"] == 2


def test_median_below_floor_becomes_30():
    samples = pd.DataFrame(
        {
            "from_stop": ["A", "A"],
            "to_stop": ["B", "B"],
            "route_id": ["R1", "R1"],
            "trip_id": ["T1", "T2"],
            "seconds": [10.0, 10.0],
        }
    )
    edges = aggregate_edges(samples, floor_s=30)
    assert len(edges) == 1
    assert edges.loc[0, "weight_s"] == 30.0


def test_two_routes_same_stops_produce_two_edges():
    samples = pd.DataFrame(
        {
            "from_stop": ["A", "A"],
            "to_stop": ["B", "B"],
            "route_id": ["R1", "R2"],
            "trip_id": ["T1", "T2"],
            "seconds": [45.0, 90.0],
        }
    )
    edges = aggregate_edges(samples, floor_s=30).sort_values("route_id").reset_index(drop=True)
    assert len(edges) == 2
    assert list(edges["route_id"]) == ["R1", "R2"]
    assert list(edges["weight_s"]) == [45.0, 90.0]
