from collections import Counter
import json
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from effects import CATEGORY, FULL, QUALITY, fortune_clue, observer_copy, role_clue
from game import Auction, Seat
from room import Room
from warehouse import Item, Placed, WarehouseFactory


class RoleTest(unittest.TestCase):
    def game(self, role, seed=21):
        qualities, categories = list(QUALITY), list(CATEGORY)
        lot = [Placed(Item(f"L{i}", qualities[i % 6], categories[i % 6], 1000 * (i + 1), 2, 2),
                      2 * (i % 5), 2 * (i // 5)) for i in range(12)]
        with patch("game.public_clue"), patch("game.role_clue"):
            return Auction(lot, [Seat("A", role)] + [Seat(str(i), "counter") for i in range(3)], Random(seed))

    def apply(self, game, turn):
        game.round = turn
        role_clue(game, 0, [{}] * 4)
        return game.players[0]

    def test_haniya_uses_entirely_unknown_items_after_first_round(self):
        game = self.game("survey")
        seat = self.apply(game, 1)
        first = set(seat.knowledge)
        self.assertEqual(len(first), 5)
        self.assertTrue(all(fields == {"quality", "shape"} for fields in seat.knowledge.values()))
        game.clue("Known value", [next(i for i in game.ids if i not in first)], "value", seat=0)
        known = set(seat.knowledge)
        self.apply(game, 2)
        self.assertEqual(len(set(seat.knowledge) - known), 2)
        self.assertTrue(all(seat.knowledge[i] == {"quality"} for i in set(seat.knowledge) - known))

    def test_followup_spectrum_counter_and_category(self):
        game = self.game("followup")
        seat = self.apply(game, 1)
        initial = set(seat.knowledge)
        self.assertEqual(len(initial), 8)
        self.assertTrue(all(fields == {"shape"} for fields in seat.knowledge.values()))
        self.apply(game, 3)
        self.assertEqual(set(seat.knowledge), initial)
        self.assertTrue(all(fields == FULL for fields in seat.knowledge.values()))

        game = self.game("spectrum")
        self.assertFalse(self.apply(game, 4).knowledge)
        seat = self.apply(game, 5)
        self.assertEqual(len(seat.knowledge), 12)
        self.assertTrue(all(fields == {"quality"} for fields in seat.knowledge.values()))

        seat = self.apply(self.game("counter"), 1)
        self.assertIn("合计 6 件", seat.clues[-1]["text"])

        game = self.game("category")
        for turn in range(1, 4):
            seat = self.apply(game, turn)
            self.assertEqual(len(seat.seen_categories), turn)
            self.assertTrue(all(fields == {"category", "shape"} for fields in seat.knowledge.values()))
        unknown = next(i for i in game.ids if i not in seat.knowledge)
        game.clue("Known quality", [unknown], "quality", seat=0)
        self.apply(game, 5)
        self.assertEqual(seat.knowledge[unknown], {"quality", "shape"})

    def test_black_feather_outcomes_match_probabilities_and_fields(self):
        counts = Counter()
        for roll in range(100):
            game = self.game("random")
            with patch.object(game.rng, "randrange", return_value=roll):
                fortune_clue(game, 0)
            seat = game.players[0]
            kind = int(seat.clues[-1]["text"].split()[1])
            counts[kind] += 1
            size, expected = [(0, set()), (1, {"shape"}), (3, FULL),
                              (6, {"quality"}), (6, {"shape"}), (1, {"value"})][kind - 1]
            self.assertEqual(len(seat.knowledge), size)
            self.assertTrue(all(fields == expected for fields in seat.knowledge.values()))
            if kind in (2, 6):
                self.assertEqual(game.lot[next(iter(seat.knowledge))].item.quality, "red")
            if kind == 6:
                tile = game.observation(0)["visible"][0]
                actual = game.lot[next(iter(seat.knowledge))]
                self.assertTrue(tile["point_marker"])
                self.assertEqual(tile["value"], actual.item.value)
                self.assertTrue(actual.x <= tile["x"] < actual.x + actual.item.width)
                self.assertTrue(actual.y <= tile["y"] < actual.y + actual.item.height)
                self.assertNotIn("w", tile)
                self.assertNotIn("quality", tile)
        self.assertEqual(counts, {1: 17, 2: 17, 3: 17, 4: 17, 5: 17, 6: 15})

    def test_value_marker_is_stable_when_quality_and_shape_are_added(self):
        game = self.game("random")
        game.clue("Value", [5], "value", seat=0)
        original = game.players[0].clues[-1]["targets"][0].copy()
        game.clue("Value again", [5], "value", seat=0)
        self.assertEqual(original, game.players[0].clues[-1]["targets"][0])
        game.clue("Quality", [5], "quality", seat=0)
        self.assertEqual(game.marker_cell(5), (original["x"], original["y"]))
        game.clue("Outline", [5], "shape", seat=0)
        tile = game.observation(0)["visible"][0]
        self.assertEqual((tile["x"], tile["y"], tile["w"], tile["h"]), (0, 2, 2, 2))
        self.assertEqual(tile["key"], original["key"])

    def test_observer_copies_distinct_items_and_respects_xun_pair(self):
        game = self.game("observer")
        game.clue("Own outline", [0], "shape", seat=0)
        game.clue("Own value", [4], "value", seat=0)
        snapshot = [
            {},
            {0: {("category", "shape")}, 1: {("quality",), ("shape",)}, 2: {("category", "shape")}},
            {1: {("shape",), ("value",)}, 3: {("identity",)}, 4: {("value",)}},
            {},
        ]
        observer_copy(game, 0, snapshot)
        targets = game.players[0].clues[-1]["targets"]
        self.assertEqual(len(targets), 3)
        self.assertEqual(set(game.players[0].knowledge), {0, 1, 2, 3, 4})
        self.assertEqual(len(game.players[0].knowledge[1]), 1)
        self.assertEqual(game.players[0].knowledge[2], {"category", "shape"})
        self.assertEqual(game.players[0].knowledge[0], {"shape"})


class RoomArchiveTest(unittest.TestCase):
    def test_completed_matches_survive_rematch_and_save_once(self):
        factory, rng = WarehouseFactory(), Random(7)
        with TemporaryDirectory() as folder:
            archive = Path(folder) / "matches.json"
            room = Room("TEST", 0, records_path=archive)
            for index in range(4):
                room.add(Seat(str(index), "counter"))
            for number in (1, 2):
                for index in range(4):
                    room.prepare(index, {"match": number - 1, "ready": True, "role": "counter", "kit": "none"},
                                 factory, rng)
                self.assertEqual(room.records_view()["completed"], number - 1)
                room.game.clue("Private for A", [0], "value", seat=0)
                for index, amount in enumerate((200_000, 50, 50)):
                    room.bid(index, amount)
                if number == 1:
                    room.bid(3, 50)
                else:
                    room.remove(3)
                room.record_finished()
                self.assertEqual(room.records_view()["completed"], number)
                self.assertEqual(json.loads(archive.read_text(encoding="utf-8")), room.records_view())
                self.assertNotIn("Private for A", archive.read_text(encoding="utf-8"))
                room.rematch()
            self.assertEqual([match["match"] for match in room.records], [1, 2])
            self.assertTrue(room.records[1]["seats"][3]["left"])
