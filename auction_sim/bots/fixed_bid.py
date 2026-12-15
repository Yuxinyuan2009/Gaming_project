"""Fixed-bid practice strategy."""


class FixedBidStrategy:
    """Bid one in every round. No instrument or RNG use."""

    def __init__(self, offset=0):
        # Older controller factories pass the seat offset.
        pass

    def choose_instrument(self, observation, kit, rng):
        return None

    def choose_bid(self, observation, max_bid, rng):
        return 1
