"""Round-trip the arena through a ZIP and validate rollback on restore errors."""

from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

from .store import Store, create_bot, read, write
from .transfer import export_zip, restore_zip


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
