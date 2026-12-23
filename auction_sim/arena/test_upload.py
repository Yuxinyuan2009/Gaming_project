"""Single-Bot imports must preserve parameters and never replace the arena."""

from http.client import HTTPConnection
from http.server import ThreadingHTTPServer
from importlib.util import find_spec
from io import BytesIO
import json
from tempfile import TemporaryDirectory
from threading import Thread
from unittest import TestCase, skipUnless
from zipfile import ZipFile

from .bundle import MAX_WEIGHTS, export_bot, read_upload
from .management import upload
from .service import Arena
from .store import Store
from .test_runner import PROBE, load


def saved(data):
    import torch
    output = BytesIO()
    torch.save(data, output)
    output.seek(0)
    return output


@skipUnless(find_spec("torch") and find_spec("numpy"), "需要 PyTorch 与 NumPy")
class UploadTest(TestCase):
    def setUp(self):
        import torch
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.store = Store(temp.name)
        self.data = dict(name="Test", owner=3, count=1, pool="lab",
                         files={"model.py": PROBE, "config.json": '{"amount": 321456}'})
        self.param = torch.nn.Parameter(torch.tensor(0.75))
        self.opt = torch.optim.Adam([self.param], lr=0.013)
        self.step(self.param, self.opt)
        self.state = {"probe": self.param.detach().clone()}
        self.full = {"model_state_dict": self.state, "optimizer_state_dict": self.opt.state_dict()}

    @staticmethod
    def step(param, optimizer):
        optimizer.zero_grad()
        (param ** 2).backward()
        optimizer.step()

    def checkpoint(self, key):
        bot = self.store.load()["bots"][key]
        return load((self.store.weights / bot["weight"]).read_bytes())

    def test_weight_only_accepts_common_formats_and_discards_optimizer(self):
        for idx, data in enumerate([self.state, {"state_dict": self.state}, self.full,
                                    {"model": self.state, "optimizer": self.opt.state_dict()}], 1):
            upload(self.store, dict(self.data, mode="weights", count=2), saved(data))
            for copy in (1, 2):
                blob = self.checkpoint(f"3-{idx}-{copy}")
                self.assertEqual(blob["model"], self.state)
                self.assertIsNone(blob["optimizer"])

    def test_next_adam_step_matches_uninterrupted_training(self):
        import torch
        from .policy import Policy

        upload(self.store, dict(self.data, mode="resume", count=2), saved(self.full))
        bots = self.store.load()["bots"]
        spec = self.store.specs({"a": bots["3-1-1"]})["a"]
        policy = Policy(spec["folder"], spec["seed"], weights=spec["weights"])
        policy.begin(True)
        self.assertEqual(policy.optimizer.param_groups[0]["lr"], 0.013)
        self.step(self.param, self.opt)
        self.step(policy.model.probe, policy.optimizer)
        torch.testing.assert_close(policy.model.probe, self.param, rtol=0, atol=0)
        torch.testing.assert_close(policy.optimizer.state_dict(), self.opt.state_dict(), rtol=0, atol=0)
        self.assertEqual(self.checkpoint("3-1-2")["optimizer"]["state"][0]["step"], 1)

    def test_failed_import_is_atomic(self):
        import torch
        world = self.store.load()
        invalid = self.opt.state_dict()
        invalid["state"][0] = dict(invalid["state"][0], exp_avg=torch.zeros(5))
        for mode, file in [
                ("resume", saved(self.state)), ("resume", saved({"model": self.state, "optimizer": {}})),
                ("resume", saved(dict(self.full, optimizer_type="SGD"))),
                ("resume", saved(dict(self.full, optimizer_state_dict=invalid))),
                ("weights", saved({"other": torch.ones(1)})), ("weights", BytesIO(b"bad data")),
                ("weights", None), ("random", saved(self.state)), ("invalid", None)]:
            with self.subTest(mode=mode), self.assertRaises(ValueError):
                upload(self.store, dict(self.data, mode=mode), file)
            self.assertEqual(self.store.load(), world)
            self.assertEqual(list(self.store.models.glob("*")), [])
            self.assertEqual(list(self.store.weights.glob("*")), [])
        upload(self.store, self.data)
        self.assertIn("3-1-1", self.store.load()["bots"])

    def test_fixed_upload_stays_unique_after_reimport(self):
        from .bundle import export_bot
        source = PROBE.replace("class Model(torch.nn.Module):", "class Model(torch.nn.Module):\n    arena_trainable = False")
        upload(self.store, dict(self.data, count=5, files={**self.data["files"], "model.py": source}))
        blob = export_bot(self.store, "3-1-0")
        meta = dict(self.data, owner=1, files={}, count=3, mode="weights", checkpointName="fixed.zip")
        raw = json.dumps(meta).encode() + b"\n" + blob
        with read_upload(BytesIO(raw), len(raw)) as (data, checkpoint):
            upload(self.store, data, checkpoint)
        bots = self.store.load()["bots"]
        self.assertEqual([k for k in bots if k.startswith("3-")], ["3-1-0", "3-2-0"])
        self.assertTrue(bots["3-2-0"]["frozen"])
        self.assertEqual(bots["3-2-0"]["weight"], bots["3-1-0"]["weight"])

    def test_reject_truncated_oversize_and_wrong_archive(self):
        meta = b'{"checkpointName":"x.pt"}\n'
        for size in (len(meta), len(meta) + 3, len(meta) + MAX_WEIGHTS + 1):
            with self.assertRaises(ValueError), read_upload(BytesIO(meta), size):
                self.fail()
        buf = BytesIO()
        with ZipFile(buf, "w") as z:
            z.writestr("records.json", "{}")
        raw = b'{"checkpointName":"arena.zip"}\n' + buf.getvalue()
        with self.assertRaisesRegex(ValueError, "迁移续训"), read_upload(BytesIO(raw), len(raw)):
            self.fail()
        with self.assertRaises(ValueError):
            export_bot(self.store, "0-1-0")

    def entry(self, i, **options):
        config = dict(arena_release=f"2-999-{i}", arena_trainable=i != 0, amount=321456)
        files = {**self.data["files"], "config.json": json.dumps(config)}
        return dict({**self.data, "mode": "weights", "files": files, "owner": 2}, **options)

    def test_numbered_entries_preserve_seats(self):
        from .transfer import export_zip, restore_zip
        for i in (3, 0, 2, 1):
            upload(self.store, self.entry(i), saved(self.state))
            key = f"2-999-{i}"
            bot = self.store.load()["bots"][key]
            self.assertEqual(bot["frozen"], i == 0)
            self.assertEqual(bot["singleton"], i == 0)
            self.assertEqual(self.checkpoint(key)["model"], self.state)
            world = self.store.load()
            with self.assertRaisesRegex(ValueError, "未覆盖"):
                upload(self.store, self.entry(i), saved(self.state))
            self.assertEqual(world, self.store.load())
        upload(self.store, dict(self.data, owner=2), None)
        self.assertIn("2-1-1", self.store.load()["bots"])
        with TemporaryDirectory() as root:
            second = Store(root)
            for i in range(4):
                meta = dict(self.data, owner=1, files={}, mode="weights", checkpointName="x.zip")
                raw = json.dumps(meta).encode() + b"\n" + export_bot(self.store, f"2-999-{i}")
                with read_upload(BytesIO(raw), len(raw)) as (data, checkpoint):
                    upload(second, data, checkpoint)
                self.assertIn(f"2-999-{i}", second.load()["bots"])
                export_zip(second)
            restore_zip(second, export_zip(self.store))
            self.assertEqual(self.store.load(), second.load())

    def test_numbered_import_failure_preserves_roster(self):
        world = self.store.load()
        for data in [self.entry(0, owner=3), self.entry(1, count=3), self.entry(4)]:
            with self.assertRaises(ValueError):
                upload(self.store, data, saved(self.state))
        with self.assertRaises(ValueError):
            upload(self.store, self.entry(0), saved({"invalid": self.param.detach()}))
        self.assertEqual(self.store.load(), world)
        self.assertFalse((self.store.models / "2-999").exists())
        upload(self.store, self.entry(0), saved(self.state))
        world = self.store.load()
        bad = self.entry(1)
        bad["files"]["model.py"] += "\n"
        with self.assertRaisesRegex(ValueError, "版本不同"):
            upload(self.store, bad, saved(self.state))
        self.assertEqual(self.store.load(), world)

    def test_http_round_trip_and_lan_permissions(self):
        from server import Handler

        server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.addCleanup(server.server_close)
        server.arena = Arena(self.store)
        self.addCleanup(server.arena.close)
        Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.shutdown)

        def request(route, data=None, key=True, status=200):
            conn = HTTPConnection(*server.server_address, timeout=20)
            headers = {"Host": "arena.local", "Content-Type": "application/octet-stream"}
            if key:
                headers["X-Arena-Key"] = server.arena.key
            try:
                conn.request("POST" if data else "GET", "/api/arena/" + route, data, headers)
                response = conn.getresponse()
                body = response.read()
                self.assertEqual(response.status, status, body[:300])
                return body
            finally:
                conn.close()

        source = PROBE.replace("\n", "\r\n")
        meta = dict(self.data, mode="resume", checkpointName="trained.pth",
                    files={**self.data["files"], "model.py": source})
        raw = json.dumps(meta).encode() + b"\n" + saved(self.full).read()
        request("upload", raw, key=False, status=403)
        request("upload", raw)
        request("bot-export?id=3-1-1", key=False, status=403)
        bundle = request("bot-export?id=3-1-1")
        with ZipFile(BytesIO(bundle)) as files:
            self.assertEqual(set(files.namelist()), {"weights.pt", "model.py", "config.json"})
            self.assertEqual(files.read("model.py"), source.encode())
        for mode in ("resume", "weights"):
            meta.update(files={}, mode=mode, checkpointName="bot.zip")
            request("upload", json.dumps(meta).encode() + b"\n" + bundle)
        self.assertEqual(self.checkpoint("3-1-1"), self.checkpoint("3-2-1"))
        self.assertEqual((self.store.models / "3-2" / "model.py").read_bytes(), source.encode())
        self.assertEqual(self.checkpoint("3-3-1")["model"], self.state)
        self.assertIsNone(self.checkpoint("3-3-1")["optimizer"])
        self.assertEqual(len(self.store.load()["bots"]), 7)
