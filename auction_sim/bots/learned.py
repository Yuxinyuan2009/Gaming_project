"""Inference for the trained correction to the hand-written valuation."""

from functools import lru_cache
import json
from pathlib import Path

from effects import QUALITY


FEATURES = (
    "baseline", "known_value", "visible_count", "known_price_count", "known_cells",
    *(f"quality_{quality}" for quality in QUALITY),
    *(f"round_{number}" for number in range(2, 7)),
)


def features(observation, baseline):
    visible = observation["visible"]
    return (
        baseline,
        sum(item.get("value", 0) for item in visible),
        len(visible),
        sum("value" in item for item in visible),
        sum(item["w"] * item["h"] for item in visible if "w" in item),
        *(sum(item.get("quality") == quality for item in visible) for quality in QUALITY),
        *(int(observation["round"] == number) for number in range(2, 7)),
    )


def estimator(model):
    if tuple(model["features"]) != FEATURES:
        raise ValueError("Model feature schema differs from the current estimator.")
    parameters = tuple(zip(model["mean"], model["scale"], model["weights"], strict=True))
    if len(parameters) != len(FEATURES):
        raise ValueError("Model parameters do not match the feature schema.")
    intercept = model["intercept"]

    def predict(observation, baseline):
        inputs = features(observation, baseline)
        correction = sum(
            (value - mean) / scale * weight
            for value, (mean, scale, weight) in zip(inputs, parameters)
        ) + intercept
        return max(inputs[1], int(baseline + correction))

    return predict


CHECKPOINT = Path(__file__).with_name("learned_value.json")


@lru_cache(maxsize=1)
def default_estimator():
    return estimator(json.loads(CHECKPOINT.read_text(encoding="utf-8")))
