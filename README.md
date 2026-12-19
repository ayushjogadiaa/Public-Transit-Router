# Public-Transit-Router
Standard maps are all about speed and completely ignore the real world friction of commuting (e.g. "I have a lot of luggage, minimise transfers", "avoid the monsoon water logged corridors", "explain the local fare/pass rules"). LLMs on the other hand just hallucinate routes and transfers that are impossible to travel through.

## Data decisions
- **Why NMMT over KDMT:** NMMT has 98.8% trip coverage in `stop_times.txt` (~1,900 active stops and ~30 trips per route), giving a dense, reliable network. KDMT only has ~10% coverage (39 trips across 190 routes), which leaves most of its network disconnected.
- **Directed edge construction:** Edges are built from consecutive stop pairs within each trip (`next_arrival - current_departure`). Samples with missing or negative durations are dropped before aggregating the median travel time (`weight_s`) per `(from_stop, to_stop, route_id)`.
- **30 s floor & implied-speed check:** Many GTFS stop times are rounded to whole minutes, producing 0 s hops between nearby stops and implausibly high implied speeds. Applying a 30 s minimum floor to `weight_s` after taking the median prevents zero-cost edges and keeps implied inter-stop speeds physically realistic.
- **Future work:** Incorporate BEST and expand from a single-agency graph to a connected multi-agency transit graph with transfer edges.

## Routing
The router runs Dijkstra over `(stop, route)` states using a configurable transfer penalty (`penalty_s`) so paths can trade off travel time against fewer bus transfers.
