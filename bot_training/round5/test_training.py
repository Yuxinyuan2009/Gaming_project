"""Small checks for the NumPy optimizer input, sampler and replay path."""

import unittest
import numpy as np

from collect import chunk, label, manifest, play, verify
from train import choices, eligible, gradients
from bots.round5 import choose, offers


class TrainingTest(unittest.TestCase):
    def test_masked_gradients(self):
        rng = np.random.default_rng(104)
        x, y = rng.normal(size=(8, 5)), rng.normal(size=(8, 7))
        mask = rng.random(y.shape) > .4
        params = [rng.normal(size=s) for s in [(5, 4), 4, (4, 3), 3, (3, 7), 7]]
        _, analytic = gradients(params, x, y, mask)
        for param, grad in zip(params, analytic):
            direction = rng.normal(size=param.shape)
            original = param.copy()
            values = []
            for h in (1e-6, -1e-6):
                param[:] = original + h * direction
                values.append(gradients(params, x, y, mask)[0] / mask.sum())
            param[:] = original
            numerical = (values[0] - values[1]) / 2e-6
            self.assertAlmostEqual(float((grad * direction).sum()), numerical, places=6)

    def test_decision_parity_with_duplicate_prices(self):
        amounts = np.array([offers(i, 1, 100) for i in range(101)])
        rng = np.random.default_rng(67)
        scores = rng.integers(0, 5, (len(amounts), 7)) * .01
        predicted = choices(scores, eligible(amounts), 20000)
        expected = [choose(row, values, 20000) for row, values in zip(amounts, scores)]
        np.testing.assert_array_equal(amounts[np.arange(len(amounts)), predicted], expected)

    def test_replay_tied_bids_and_independent_randomness(self):
        seeds = manifest("pilot", "mixed")[:32]
        data = chunk(("mixed", seeds, 0))
        i = np.flatnonzero(data["reached"])[0]
        single = play("mixed", seeds[i:i+1], data["seat"][i:i+1])
        np.testing.assert_array_equal(data["tape"][i], single["tape"][0])
        seat = data["seat"][i]
        rivals = [j for j in range(4) if j != seat]
        data["amounts"][i, 1] = max(data["tape"][i, 9, rivals])
        label("mixed", data)
        self.assertGreater(data["ties"], 0)
        verify("mixed", data, np.array([i]), np.array([1]))
        # Force two opponents to share the top price above every target bid.
        data["tape"][i, 9, rivals[:2]] = 1000000000
        data["net"][i, 0] = -data["cost"][i]
        data["won"][i, 0] = data["expensive"][i, 0] = False
        label("mixed", data)
        self.assertGreaterEqual(data["ties"], 8)
        verify("mixed", data, np.repeat(i, 8), np.arange(8))


if __name__ == "__main__":
    unittest.main()
