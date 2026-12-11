"""Convert raw GTFS files into a static directed graph for a single agency."""

from __future__ import annotations

import argparse
from pathlib import Path
import pandas as pd


def load_gtfs(
    raw_dir: str | Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load stops, routes, trips, and stop_times from raw GTFS text files."""
    raw_path = Path(raw_dir)
    stops = pd.read_csv(
        raw_path / "stops.txt",
        dtype={"stop_id": str},
    )
    routes = pd.read_csv(
        raw_path / "routes.txt",
        dtype={"route_id": str, "agency_id": str},
    )
    trips = pd.read_csv(
        raw_path / "trips.txt",
        dtype={"route_id": str, "trip_id": str},
    )
    stop_times = pd.read_csv(
        raw_path / "stop_times.txt",
        usecols=[
            "trip_id",
            "stop_id",
            "stop_sequence",
            "arrival_time",
            "departure_time",
        ],
        dtype={
            "trip_id": str,
            "stop_id": str,
            "arrival_time": str,
            "departure_time": str,
        },
    )
    stop_times["stop_sequence"] = stop_times["stop_sequence"].astype(int)
    return stops, routes, trips, stop_times


def filter_agency(
    routes: pd.DataFrame,
    trips: pd.DataFrame,
    stop_times: pd.DataFrame,
    agency_id: str,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Filter routes, trips, and stop_times to one agency using joins only."""
    filtered_routes = routes[routes["agency_id"] == agency_id].copy()
    filtered_trips = trips.merge(
        filtered_routes[["route_id"]].drop_duplicates(),
        on="route_id",
        how="inner",
    )
    filtered_stop_times = stop_times.merge(
        filtered_trips[["trip_id", "route_id"]].drop_duplicates(),
        on="trip_id",
        how="inner",
    )
    return filtered_routes, filtered_trips, filtered_stop_times


def gtfs_time_to_seconds(t: str | float | None | pd.Series) -> float | pd.Series:
    """Convert GTFS HH:MM:SS time(s) to total seconds without modulo-24 wrapping."""
    if isinstance(t, pd.Series):
        parts = t.astype("string").str.strip().str.extract(r"^(\d+):(\d{1,2}):(\d{1,2})$")
        hours = pd.to_numeric(parts[0], errors="coerce")
        minutes = pd.to_numeric(parts[1], errors="coerce")
        seconds = pd.to_numeric(parts[2], errors="coerce")
        return hours * 3600 + minutes * 60 + seconds

    if pd.isna(t) or not isinstance(t, str):
        return float("nan")
    text = t.strip()
    if not text:
        return float("nan")
    parts = text.split(":")
    if len(parts) != 3:
        return float("nan")
    try:
        hours, minutes, seconds = int(parts[0]), int(parts[1]), int(parts[2])
    except ValueError:
        return float("nan")
    if hours < 0 or minutes < 0 or seconds < 0:
        return float("nan")
    return float(hours * 3600 + minutes * 60 + seconds)


def build_edge_samples(st: pd.DataFrame) -> pd.DataFrame:
    """Pair consecutive stops within each trip to compute directed edge travel-time samples."""
    ordered = st.sort_values(["trip_id", "stop_sequence"]).reset_index(drop=True)
    shifted = ordered.groupby("trip_id", sort=False)[["stop_id", "arrival_time"]].shift(-1)

    valid_next = shifted["stop_id"].notna()
    samples = pd.DataFrame(
        {
            "from_stop": ordered.loc[valid_next, "stop_id"],
            "to_stop": shifted.loc[valid_next, "stop_id"],
            "route_id": ordered.loc[valid_next, "route_id"],
            "trip_id": ordered.loc[valid_next, "trip_id"],
            "seconds": (
                gtfs_time_to_seconds(shifted.loc[valid_next, "arrival_time"])
                - gtfs_time_to_seconds(ordered.loc[valid_next, "departure_time"])
            ),
        }
    )

    missing_mask = samples["seconds"].isna()
    n_dropped_missing = int(missing_mask.sum())
    print(f"Dropped edge samples with missing time: {n_dropped_missing}")

    return samples.loc[~missing_mask].reset_index(drop=True)


def aggregate_edges(samples: pd.DataFrame, floor_s: int = 30) -> pd.DataFrame:
    """Drop negative samples, aggregate median edge weights per route, and apply a floor."""
    neg_mask = samples["seconds"] < 0
    n_dropped_neg = int(neg_mask.sum())
    print(f"Dropped negative edge samples (seconds < 0): {n_dropped_neg}")

    clean = samples.loc[~neg_mask]
    edges = (
        clean.groupby(["from_stop", "to_stop", "route_id"], as_index=False)
        .agg(
            weight_s=("seconds", "median"),
            n_samples=("seconds", "count"),
        )
    )

    floored_mask = edges["weight_s"] < floor_s
    n_floored = int(floored_mask.sum())
    edges["weight_s"] = edges["weight_s"].clip(lower=floor_s)
    print(f"Floored edges (weight_s < {floor_s}s -> {floor_s}s): {n_floored}")

    return edges


def build_stops(stops: pd.DataFrame, edges: pd.DataFrame) -> pd.DataFrame:
    """Filter stops to those referenced in edges with standard output columns."""
    used_stop_ids = pd.Index(edges["from_stop"]).union(pd.Index(edges["to_stop"]))
    filtered = stops[stops["stop_id"].isin(used_stop_ids)]
    return filtered[["stop_id", "stop_name", "stop_lat", "stop_lon"]].reset_index(drop=True)


def main() -> None:
    """Run the GTFS-to-graph pipeline for a given agency and write stops.csv and edges.csv."""
    parser = argparse.ArgumentParser(description="Build static transit graph from GTFS.")
    parser.add_argument("--agency", required=True, help="Agency ID (e.g. KDMT)")
    args = parser.parse_args()

    agency_id = args.agency
    raw_dir = Path("data/raw")
    out_dir = Path("data/processed") / agency_id.lower()
    out_dir.mkdir(parents=True, exist_ok=True)

    stops, routes, trips, stop_times = load_gtfs(raw_dir)
    f_routes, f_trips, f_stop_times = filter_agency(routes, trips, stop_times, agency_id)

    samples = build_edge_samples(f_stop_times)
    edges = aggregate_edges(samples)
    out_stops = build_stops(stops, edges)

    stops_path = out_dir / "stops.csv"
    edges_path = out_dir / "edges.csv"
    out_stops.to_csv(stops_path, index=False)
    edges.to_csv(edges_path, index=False)

    expected_candidates = len(f_stop_times) - len(f_trips)
    actual_candidates = int(
        f_stop_times.groupby("trip_id", sort=False)["stop_id"].shift(-1).notna().sum()
    )
    match_status = "MATCH" if expected_candidates == actual_candidates else "MISMATCH"

    print(f"Summary for agency '{agency_id}':")
    print(f"  Routes:           {len(f_routes)}")
    print(f"  Trips:            {len(f_trips)}")
    print(f"  Stop_times rows:  {len(f_stop_times)}")
    print(f"  Edge candidates:  {actual_candidates} (after dropping last stop per trip)")
    print(
        f"  Candidate check:  expected={expected_candidates} "
        f"(stop_times - trips), actual={actual_candidates} [{match_status}]"
    )
    print(f"  Valid samples:    {len(samples)}")
    print(f"  Final stops:      {len(out_stops)}")
    print(f"  Final edges:      {len(edges)}")
    print(f"  Output stops:     {stops_path.resolve()}")
    print(f"  Output edges:     {edges_path.resolve()}")

    prefix = f"{agency_id}_"
    bad_stops = out_stops[~out_stops["stop_id"].str.startswith(prefix)]
    if not bad_stops.empty:
        print(
            f"WARNING: {len(bad_stops)} output stop_id(s) do not start with '{prefix}'."
        )


if __name__ == "__main__":
    main()
