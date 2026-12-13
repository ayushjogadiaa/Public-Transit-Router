def transfer_cost(
    current_route: str | None, next_route: str, penalty_s: float
) -> float:
    """Return 0.0 when current_route is None (boarding the first bus).
    Return 0.0 when current_route == next_route (staying on the same bus).
    Return penalty_s otherwise (switching to a different bus).
    """
    if penalty_s < 0:
        raise ValueError(f"penalty_s must be non-negative, got {penalty_s}.")
    if current_route is None:
        return 0.0
    if current_route == next_route:
        return 0.0
    return penalty_s
