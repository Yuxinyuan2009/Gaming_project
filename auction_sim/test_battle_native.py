import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from battle import BattleConfig, simulate_battle
from battle_native import BLOCK_SIZE, NativeBattle
from warehouse import WarehouseFactory


PRESET = {"mode": "preset"}
DEFAULT = {"strategy": "estimate", "role": PRESET, "kit": PRESET}


def fixed(choice):
    return {"mode": "fixed", "choice": choice}


def config(matches, *, seed=42, bots=None):
    return BattleConfig.parse({"matches": matches, "seed": seed, "bots": bots or [DEFAULT] * 4})


class NativeBattleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.factory = WarehouseFactory()

    def assert_reference(self, factory, settings):
        callbacks = {"stopped": lambda: False, "progress": lambda _: None}
        expected = simulate_battle(factory, settings, **callbacks)
        actual = NativeBattle(factory, settings, workers=2).run(**callbacks)
        self.assertEqual(actual, expected)
        return actual

    def test_preset_estimation_matches_reference(self):
        self.assert_reference(self.factory, config(280))

    def test_mixed_strategies_and_distributions_match_reference(self):
        bots = [
            {"strategy": "fixed", "role": fixed("observer"), "kit": fixed("supreme")},
            {"strategy": "fixed", "role": fixed("category"), "kit": fixed("super")},
            {"strategy": "estimate", "role": {"mode": "custom", "weights": {"survey": 33.3, "random": 66.7}},
             "kit": {"mode": "custom", "weights": {"none": 70.1, "tech": 29.9}}},
            {"strategy": "fixed", "role": PRESET, "kit": fixed("tech")},
        ]
        self.assert_reference(self.factory, config(280, seed=2**32 - 1, bots=bots))

    def test_tie_after_extra_round_and_no_positive_bid(self):
        settings = config(7, bots=[{"strategy": "estimate", "role": fixed("counter"), "kit": fixed("none")}] * 4)
        with TemporaryDirectory() as folder:
            model_file = Path(folder) / "model.json"
            for value, rounds in [(1, 1), (2, 6)]:
                with self.subTest(value=value):
                    model = {
                        "items": [{"id": "L001", "quality": "white", "category": "tech",
                                   "value": value, "w": 1, "h": 1, "weight": 1}],
                        "thresholds": [[1, 1]],
                        "placement": "draw_order",
                    }
                    model_file.write_text(json.dumps(model), encoding="utf-8")
                    actual = self.assert_reference(WarehouseFactory(model_file), settings)
                    self.assertEqual(actual["sold"], 0)
                    self.assertEqual(actual["rounds"], rounds * settings.matches)

    def test_parallel_and_cancelled_reports_match_the_completed_prefix(self):
        finished = []
        native = NativeBattle(self.factory, config(1_000_000), workers=2)
        partial = native.run(stopped=lambda: bool(finished), progress=finished.append)
        self.assertEqual(finished, [2 * BLOCK_SIZE])
        linear = NativeBattle(self.factory, config(partial["completed"]), workers=1)
        self.assertEqual(partial, linear.run(stopped=lambda: False, progress=lambda _: None))


if __name__ == "__main__":
    unittest.main()
