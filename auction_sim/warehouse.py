"""Independent weighted draws and top-left rectangle placement."""

from dataclasses import dataclass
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


def place_shapes(shapes, height=HEIGHT):
    """Return each input rectangle's top-left cell, or None if one will not fit."""
    rows = [0] * height
    positions = []
    for w, h in shapes:
        valid_columns = (1 << (WIDTH + 1 - w)) - 1
        for y in range(height + 1 - h):
            occupancy = 0
            for row in range(y, y + h):
                occupancy |= rows[row]
            blocked = occupancy
            for offset in range(1, w):
                blocked |= occupancy >> offset
            free = valid_columns & ~blocked
            if free:
                bit = free & -free
                x = bit.bit_length() - 1
                mask = ((1 << w) - 1) << x
                for row in range(y, y + h):
                    rows[row] |= mask
                positions.append((x, y))
                break
        else:
            return None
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
        self.shuffle = data["placement"] == "reshuffle"

    def draw(self, rng: Random):
        threshold = rng.choices(self.thresholds, self.threshold_weights)[0]
        for attempt in range(100):
            drawn = []
            area = 0
            # Drawing slightly ahead is just an optimization. The first crossing
            # determines the warehouse, and all unused independent draws are discarded.
            while area < threshold:
                for item in rng.choices(self.items, self.weights, k=min(32, threshold - area)):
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
