"""Independent weighted draws and top-left rectangle placement."""

from dataclasses import dataclass
from functools import lru_cache
from itertools import accumulate
import json
from pathlib import Path
from random import Random

WIDTH, HEIGHT = 10, 25
DATA_FILE = Path(__file__).with_name("model.json")


def load_model(filename=DATA_FILE):
    data = json.loads(Path(filename).read_text(encoding="utf-8"))
    for row in data["items"]:
        if row["quality"] == "special":
            row["quality"] = "red"
    return data


@dataclass(frozen=True)
class Item:
    code: str
    quality: str
    category: str
    value: int
    width: int
    height: int

    @property
    def area(self):
        return self.width * self.height


@dataclass(frozen=True)
class Placed:
    item: Item
    x: int
    y: int


@lru_cache(maxsize=256)
def placement_masks(w, h, height):
    row = (1 << (WIDTH + 1 - w)) - 1
    valid = sum(row << (WIDTH * y) for y in range(height - h + 1))
    occupied_row = (1 << w) - 1
    footprint = sum(occupied_row << (WIDTH * y) for y in range(h))
    return valid, footprint


def place_shapes(shapes, height=HEIGHT):
    """Return the first available anchor for each rectangle in row-major order."""
    occupied = 0
    positions = []
    for w, h in shapes:
        valid, footprint = placement_masks(w, h, height)
        # Shift occupied cells back to the anchors whose footprints would cover them.
        horizontal = occupied
        for offset in range(1, w):
            horizontal |= occupied >> offset
        blocked = horizontal
        for offset in range(WIDTH, h * WIDTH, WIDTH):
            blocked |= horizontal >> offset
        free = valid & ~blocked
        if not free:
            return None
        anchor = (free & -free).bit_length() - 1
        y, x = divmod(anchor, WIDTH)
        positions.append((x, y))
        occupied |= footprint << anchor
    return positions


class WarehouseFactory:
    def __init__(self, filename=DATA_FILE):
        data = load_model(filename)
        self.items = [
            Item(row["id"], row["quality"], row["category"], row["value"], row["w"], row["h"])
            for row in data["items"]
        ]
        self.weights = [row["weight"] for row in data["items"]]
        self.thresholds = [row[0] for row in data["thresholds"]]
        self.threshold_weights = [row[1] for row in data["thresholds"]]
        self.item_cdf = tuple(accumulate(self.weights))
        self.threshold_cdf = tuple(accumulate(self.threshold_weights))
        self.shuffle = data["placement"] == "reshuffle"

    def draw(self, rng: Random):
        threshold = rng.choices(self.thresholds, cum_weights=self.threshold_cdf)[0]
        for attempt in range(100):
            drawn = []
            area = 0
            # Drawing slightly ahead is just an optimization. The first crossing
            # determines the warehouse, and all unused independent draws are discarded.
            while area < threshold:
                for item in rng.choices(self.items, cum_weights=self.item_cdf, k=min(32, threshold - area)):
                    drawn.append(item)
                    area += item.area
                    if area >= threshold:
                        break
            if self.shuffle:
                rng.shuffle(drawn)
            positions = place_shapes((item.width, item.height) for item in drawn)
            if positions is not None:
                return threshold, tuple(Placed(item, x, y) for item, (x, y) in zip(drawn, positions))
        raise RuntimeError(f"Could not fit a warehouse with threshold {threshold}")
