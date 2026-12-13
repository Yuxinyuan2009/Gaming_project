"""Inference for the trained correction to the hand-written valuation."""

from functools import lru_cache
import json
import logging
from pathlib import Path

from bots.base import visible_count
from effects import QUALITY


FEATURES = (
    "baseline", "known_value", "visible_count", "known_price_count", "known_cells",
    *(f"quality_{quality}" for quality in QUALITY),
    *(f"round_{number}" for number in range(2, 7)),
)


ROUND_FEATURES = tuple(tuple(int(turn == j) for j in range(2, 7)) for turn in range(1, 7))


def features(observation, baseline):
    facts = observation.get("facts")
    if facts is not None:
        return (baseline, facts.known_value, visible_count(observation), facts.known_prices, facts.known_cells,
                *facts.quality_counts, *ROUND_FEATURES[observation["round"] - 1])
    known_value = known_price_count = known_cells = 0
    quality_counts = dict.fromkeys(QUALITY, 0)
    visible = observation["visible"]
    for item in visible:
        price = item.get("value")
        if price is not None:
            known_value += price
            known_price_count += 1
        width = item.get("w")
        if width is not None:
            known_cells += width * item["h"]
        quality = item.get("quality")
        if quality in quality_counts:
            quality_counts[quality] += 1
    return (
        baseline,
        known_value,
        len(visible),
        known_price_count,
        known_cells,
        *quality_counts.values(),
        *ROUND_FEATURES[observation["round"] - 1],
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


HERE = Path(__file__).resolve().parent
CHECKPOINT = HERE / "learned_value.json"


def estimator_for(filename):
    return estimator(json.loads((HERE / filename).read_text(encoding="utf-8")))


@lru_cache(maxsize=None)
def safe_estimator(filename):
    """Load a valuation model, falling back to the hand-written estimate.

    A broken or missing checkpoint must not make a room impossible to start;
    the auction still works with the baseline valuation.
    """
    try:
        return estimator_for(filename)
    except Exception as error:
        logging.warning("训练版估值模型 %s 加载失败，回退到手写估价：%s", filename, error)
        return None


@lru_cache(maxsize=1)
def default_estimator():
    return estimator_for(CHECKPOINT.name)
