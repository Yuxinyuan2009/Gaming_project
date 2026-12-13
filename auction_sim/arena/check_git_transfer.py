"""Opt-in local Git LFS integration check: python -m unittest arena.check_git_transfer."""

from pathlib import Path
from subprocess import run
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import transfer
from .store import Store


class GitTransferTest(unittest.TestCase):
    def test_git_handoff_and_stale_writer(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            remote = root / "remote.git"
            repo = root / "source"
            a, b = Store(root / "a"), Store(root / "b")
            run(["git", "init", "-q", "--bare", remote], check=True)
            run(["git", "init", "-q", repo], check=True)
            run(["git", "remote", "add", "origin", str(remote)], check=True, cwd=repo)
            with patch.object(transfer, "REPO", repo):
                transfer.sync(a, "push")
                transfer.sync(b, "pull")
                self.assertEqual(a.load()["bots"], b.load()["bots"])
                with b.edit() as (_, world):
                    world["trainingGames"] = 20
                transfer.sync(b, "push")
                with self.assertRaisesRegex(ValueError, "远端检查点已更新"):
                    transfer.sync(a, "push")
                transfer.sync(a, "pull")
            self.assertEqual(a.load(), b.load())
            self.assertFalse((repo / "arena.zip").exists())
