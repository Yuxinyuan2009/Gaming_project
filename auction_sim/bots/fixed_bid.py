"""Fixed-bid practice strategy."""


class FixedBidStrategy:
    """Original practice opponent with a seat-specific offset."""

    BIDS = (666, 667, 668, 669)

    def __init__(self, offset):
        self.offset = offset

    def choose_instrument(self, observation, kit, rng):
        slots = observation.get("tool_slots")
        if slots is None:
            slots = [tool["slot"] for tool in observation["tools"] if tool["enabled"]]
        return rng.choice(slots) if slots else None

    def choose_bid(self, observation, max_bid, rng):
        offset = observation["round"] - 1 + self.offset
        return max(observation["minimum"], self.BIDS[offset % len(self.BIDS)])
