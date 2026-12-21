"""Round-trip the arena through a ZIP and validate rollback on restore errors."""

from copy import deepcopy
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from .identifiers import rename, reassign
from .store import Store, create_bot, migrate, read, write
from .transfer import MODEL, export_zip, restore_zip


class TransferTest(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.a = Store(self.root / "a")
        self.b = Store(self.root / "b")
        with self.a.edit() as (db, world):
            folder = self.a.models / "1-1"
            folder.mkdir(parents=True)
            (folder / "model.py").write_text("class Model: pass")
            (folder / "config.json").write_text("{}")
            world["models"]["1-1"] = dict(id="1-1", owner=1, name="Test", counter=0)
            bot = create_bot(world, "1-1", "active")
            bot["weight"] = self.a.save_weights(b"network")
            world["jobs"].append(dict(status="queued", step=1, done=5, total=15,
                                      roster=list(world["bots"]),
                                      temporary={"trainee": self.a.save_weights(b"trainee")}))
            write(db, "chart", [{"games": 5}])
        self.a.save_weights(b"obsolete")

    def test_upgrade_v1_preserves_frozen_learners_and_nested_references(self):
        fixed, learner = "0-1-0", "1-1-1"
        with self.a.edit() as (db, world):
            world["bots"][learner].update(name="0-1-1", frozen=True, parent=fixed,
                reports={"active": {"opponents": {fixed: 3}}},
                robust=[dict(target=fixed, challenger=learner)])
            world["history"].append(dict(roster=deepcopy(world["bots"]), born=[], retired=[fixed],
                                         ranking=list(world["bots"])))
            world["jobs"][0].update(status="paused", recent={fixed: [5, 1]},
                config=dict(target=fixed, pairs=[[fixed, learner]]), attempts=[dict(gate=fixed)])
            write(db, "chart", [dict(means={fixed: 3}, recent={fixed: 4})])
            for path in ("stats/train/", "pending/job/"):
                write(db, path + fixed, {"groups": {"opponent": {learner: [1, 2]}}})
                write(db, path + learner, {"groups": {"opponent": {fixed: [1, 3]}}})
            expected = deepcopy(world)
            world["version"] = 1
            old = {k: k[:-1] + "1" for k, b in world["bots"].items() if b.get("singleton")}
            migrate(db, world, lambda data: rename(data, old))
        upgraded = Store(self.a.root)
        self.assertEqual(upgraded.load(), expected)
        with upgraded.connect(False) as db:
            self.assertEqual(read(db, "chart")[0]["means"], {fixed: 3})
            for path in ("stats/train/", "pending/job/"):
                self.assertIsNone(read(db, path + "0-1-1"))
                self.assertEqual(read(db, path + learner)["groups"]["opponent"], {fixed: [1, 3]})
                self.assertIsNotNone(read(db, path + fixed))
        restore_zip(self.b, export_zip(upgraded))
        self.assertEqual(Store(self.b.root).load(), expected)

    def test_archive(self):
        original = self.b.load()
        blob = export_zip(self.a)
        unsafe = BytesIO(blob)
        with ZipFile(unsafe, "a") as archive:
            archive.writestr("../foreign.txt", b"malicious")
        with self.assertRaises(ValueError):
            restore_zip(self.b, unsafe.getvalue())
        self.assertEqual(original, self.b.load())
        self.assertFalse((self.root / "foreign.txt").exists())
        restore_zip(self.b, blob)
        self.assertEqual("paused", self.b.load()["jobs"][0]["status"])
        self.assertEqual("queued", self.a.load()["jobs"][0]["status"])
        self.assertEqual({p.read_bytes() for p in self.b.weights.glob("*.pt")}, {b"network", b"trainee"})
        self.assertTrue((self.b.models / "1-1" / "model.py").exists())
        with self.b.connect(False) as db:
            self.assertEqual(read(db, "chart"), [{"games": 5}])

    def test_reassign_author_keeps_history_and_instrument_counts(self):
        with self.a.edit() as (db, world):
            world["history"] = [dict(roster=deepcopy(world["bots"]), born=["1-1-1"],
                                     retired=[], ranking=["1-1-1"])]
            write(db, "usage/job/1-1-1", {"n": 7})
            migrate(db, world, lambda records: reassign(records, {"1-1": "4-2"}))
            self.assertEqual(world["models"]["4-2"]["owner"], 4)
            self.assertEqual(world["history"][0]["roster"]["4-2-1"]["model"], "4-2")
            self.assertEqual(world["bots"]["4-2-1"]["id"], "4-2-1")
            self.assertEqual(read(db, "usage/job/4-2-1"), {"n": 7})
            self.assertIsNone(read(db, "usage/job/1-1-1"))

    def test_reserved_series(self):
        with self.a.edit() as (_, world):
            model = "2-0"
            folder = self.a.models / model
            folder.mkdir()
            (folder / "model.py").write_text("class Model: pass")
            (folder / "config.json").write_text("{}")
            world["models"][model] = dict(id=model, owner=2, name="神秘bot", counter=0)
            bot = create_bot(world, model, "active")
            bot["weight"] = self.a.save_weights(b"test")
            bot["frozen"] = True
        restore_zip(self.b, export_zip(self.a))
        world = self.b.load()
        self.assertEqual(world["bots"]["2-0-1"], bot)
        self.assertEqual(create_bot(world, model, "active")["id"], "2-0-2")
        for invalid in ("1-0", "2-00", "2-0-1", "2-0/..", "4-0"):
            self.assertIsNone(MODEL.fullmatch(invalid))

    def test_rollback_if_swapping_weights_fails(self):
        archive = export_zip(self.a)
        old = self.b.load()
        existing = self.b.weights / self.b.save_weights(b"existing")
        replace = Path.replace

        def fail(path, target):
            if target == self.b.weights and path.name == "weights":
                raise OSError("busy")
            return replace(path, target)

        with patch.object(Path, "replace", fail), self.assertRaises(OSError):
            restore_zip(self.b, archive)
        self.assertEqual(existing.read_bytes(), b"existing")
        self.assertEqual(self.b.load(), old)
        self.assertFalse((self.b.models / "1-1" / "model.py").exists())
