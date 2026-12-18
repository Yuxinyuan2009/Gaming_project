"""Portable arena checkpoints. The server serializes these operations with jobs."""

from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import re
import subprocess
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile, ZIP_DEFLATED

from .identifiers import VERSION, upgrade
from .store import BUILTINS, LEGACY_SEARCH, Store, read, referenced, write

REPO = Path(__file__).resolve().parents[2]
BRANCH = "arena-checkpoint"
FILE = "arena.zip"
TIP = "checkpoint_tip"
MODEL = re.compile(r"(?:[0-4]-[1-9][0-9]*|2-0)")
WEIGHT = re.compile(r"[a-f0-9]{64}\.pt")


def _json(data):
    return json.dumps(data, allow_nan=False, ensure_ascii=False, separators=(",", ":")).encode()


def _files(records):
    """Resolve a strict file allowlist from the index, before touching any path."""
    world = records["world"]
    if world["version"] != VERSION:
        raise ValueError("检查点格式版本不兼容，请先同步项目代码。")
    if TIP in records and not re.fullmatch("[0-9a-f]{40,64}", records[TIP]):
        raise ValueError("检查点版本标记错误。")
    for field in ("generation", "poolVersion", "labVersion", "trainingGames"):
        if type(world[field]) is not int or world[field] < 0:
            raise ValueError("检查点计数错误。")
    expected = set()
    for key, model in world["models"].items():
        if not MODEL.fullmatch(key) or model["id"] != key or int(key[0]) != model["owner"]:
            raise ValueError("检查点的模型编号错误。")
        if model.get("hasOriginal"):
            if model.get("builtin") or model.get("singleton"):
                raise ValueError("固定策略不能挂载额外原版。")
            expected.update({f"models/{key}/original/model.py", f"models/{key}/original/config.json"})
        if model.get("builtin"):
            allowed = {0: BUILTINS, 1: LEGACY_SEARCH}.get(model["owner"], ())
            if model["builtin"] not in allowed:
                raise ValueError("检查点使用了未知的内置策略。")
        else:
            if model["owner"] == 0 and key != "0-3":
                raise ValueError("检查点使用了未知的系统模型。")
            expected.update({f"models/{key}/model.py", f"models/{key}/config.json"})
    for roster in [world["bots"], *(h["roster"] for h in world["history"])]:
        for key, bot in roster.items():
            model = world["models"][bot["model"]]
            if bot.get("original") and not model.get("hasOriginal"):
                raise ValueError("检查点缺少原版模型。")
            fixed = bool(model.get("singleton") or bot.get("original"))
            suffix = "-0" if fixed else r"-[1-9][0-9]*"
            if not re.fullmatch(re.escape(model["id"]) + suffix, key) or bot.get("id", key) != key:
                raise ValueError("检查点的 Bot 编号错误。")
            if roster is world["bots"] and (bool(bot.get("singleton")) != fixed or fixed and not bot["frozen"]):
                raise ValueError("检查点的固定策略状态错误。")
            if bot["builtin"] != model.get("builtin") or (not bot["builtin"] and not bot["weight"]):
                raise ValueError("模型和 Bot 信息不匹配。")
    for job in world["jobs"]:
        if job["status"] in ("queued", "running"):
            job.update(status="paused", request=None)
        if job["status"] == "paused":
            if not set(job["roster"]) <= world["bots"].keys() or not 0 <= job["done"] <= job["total"]:
                raise ValueError("检查点存在无法恢复的任务。")
    for name in referenced(world):
        if not WEIGHT.fullmatch(name):
            raise ValueError("检查点的权重名错误。")
        expected.add("weights/" + name)
    return expected


def export_zip(store: Store) -> bytes:
    output = BytesIO()
    hashes = {}
    with store.connect(False) as db, ZipFile(output, "w", ZIP_DEFLATED, compresslevel=1) as archive:
        records = {key: json.loads(value) for key, value in db.execute("SELECT key, value FROM records")}
        for name in sorted(_files(records)):
            path = store.root / name
            if path.resolve() != store.root.resolve() / name:
                raise ValueError("检查点目录包含外部链接。")
            contents = path.read_bytes()
            digest = sha256(contents).hexdigest()
            if name.startswith("weights/") and digest != path.stem:
                raise ValueError("竞技场本地权重已损坏。")
            hashes[name] = digest
            archive.writestr(name, contents)
        metadata = _json(records)
        hashes["records.json"] = sha256(metadata).hexdigest()
        archive.writestr("records.json", metadata)
        archive.writestr("sha256.json", _json(hashes))
    return output.getvalue()


def _unpack(folder, blob):
    with ZipFile(BytesIO(blob)) as archive:
        names = archive.namelist()
        hashes = json.loads(archive.read("sha256.json"))
        metadata = archive.read("records.json")
        if hashes["records.json"] != sha256(metadata).hexdigest():
            raise ValueError("检查点记录校验失败。")
        records = json.loads(metadata)
        upgrade(records)
        files = _files(records)
        if (len(names) != len(set(names)) or set(names) != files | {"records.json", "sha256.json"}
                or set(hashes) != files | {"records.json"}):
            raise ValueError("检查点包含缺失、重复或未声明的文件。")
        for name in files:
            data = archive.read(name)
            digest = sha256(data).hexdigest()
            path = folder / name
            if digest != hashes[name] or (name.startswith("weights/") and digest != path.stem):
                raise ValueError("检查点文件校验失败。")
            if path.name == "config.json" and not isinstance(json.loads(data), dict):
                raise ValueError("模型配置应为 JSON 对象。")
            if path.name == "model.py":
                compile(data.decode("utf-8-sig"), name, "exec")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
        return records


def restore_zip(store: Store, blob: bytes, *, tip=None) -> None:
    with TemporaryDirectory(dir=store.root) as temp:
        stage = Path(temp)
        try:
            records = _unpack(stage, blob)
        except (BadZipFile, KeyError, TypeError, AttributeError, SyntaxError, RuntimeError) as exc:
            raise ValueError("迁移包损坏或结构不完整。") from exc
        if tip:
            records[TIP] = tip
        moves = []
        try:
            with store.connect() as db:
                db.execute("DELETE FROM records")
                for key, value in records.items():
                    write(db, key, value)
                for name in ("models", "weights"):
                    target = store.root / name
                    previous = stage / ("previous-" + name)
                    if target.exists():
                        target.replace(previous)
                        moves.append((previous, target))
                    source = stage / name
                    if source.exists():
                        source.replace(target)
                        moves.append((target, source))
        except BaseException:
            for current, original in reversed(moves):
                current.replace(original)
            raise


def _git(folder, *args, data=None):
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GCM_INTERACTIVE="never", GIT_LFS_SKIP_SMUDGE="0")
    try:
        result = subprocess.run(["git", *args], cwd=folder, input=data, capture_output=True,
                                env=env, timeout=600)
    except (OSError, subprocess.TimeoutExpired) as exc:
        raise ValueError("Git 不可用或连接超时，请检查安装和网络。") from exc
    if result.returncode:
        # Do not send credentials embedded in the remote URL to the client.
        raise ValueError(f"Git {args[0]} 失败，请检查 Git LFS、origin 权限、登录状态及远端是否已更新。")
    return result.stdout


def sync(store: Store, action: str) -> str:
    """Read/write exactly one LFS object on a branch independent of the source tree."""
    if action not in ("push", "pull"):
        raise ValueError("请选择 push 或 pull。")
    with store.connect(False) as db:
        base = read(db, TIP)
    with TemporaryDirectory(prefix="auction-sync-") as temp:
        folder = Path(temp)
        origin = _git(REPO, "remote", "get-url", "origin").decode().strip()
        if not re.match(r"^(?:https://|ssh://|git@|file://)", origin) and not Path(origin).is_absolute():
            origin = str((REPO / origin).resolve())
        _git(folder, "init", "--quiet", "-b", BRANCH)
        _git(folder, "config", "core.hooksPath", str(folder / ".git" / "hooks"))
        _git(folder, "remote", "add", "origin", origin)
        _git(folder, "lfs", "install", "--local")
        ref = "refs/heads/" + BRANCH
        remote = _git(folder, "ls-remote", "--refs", "origin", ref).split()
        tip = remote[0].decode() if remote else None
        if action == "push" and tip != base:
            raise ValueError("远端检查点已更新，请先导出本地备份并同步最新检查点。")
        if tip:
            _git(folder, "fetch", "--no-tags", "--depth=1", "origin", ref)
            if _git(folder, "rev-parse", "FETCH_HEAD").decode().strip() != tip:
                raise ValueError("同步期间远端已变化，请重新同步。")
        if action == "pull":
            if not tip:
                raise ValueError("尚未上传过竞技场检查点。")
            entry = f"FETCH_HEAD:{FILE}"
            if int(_git(folder, "cat-file", "-s", entry)) > 1024:
                raise ValueError("远端迁移包不是 Git LFS 文件。")
            pointer = _git(folder, "cat-file", "blob", entry)
            fields = re.fullmatch(rb"version https://git-lfs.github.com/spec/v1\noid sha256:([0-9a-f]{64})\nsize (\d+)\n", pointer)
            if not fields:
                raise ValueError("远端 Git LFS 指针格式错误。")
            blob = _git(folder, "lfs", "smudge", "--", FILE, data=pointer)
            if len(blob) != int(fields[2]) or sha256(blob).hexdigest().encode() != fields[1]:
                raise ValueError("Git LFS 内容校验失败。")
            restore_zip(store, blob, tip=tip)
            return f"已恢复 {BRANCH} {tip[:8]}，请在队列中继续任务。"

        if tip:
            _git(folder, "update-ref", "HEAD", tip)
        (folder / ".gitattributes").write_bytes(b"arena.zip filter=lfs diff=lfs merge=lfs -text\n")
        (folder / FILE).write_bytes(export_zip(store))
        _git(folder, "add", "-f", "--", ".gitattributes", FILE)
        _git(folder, "-c", "user.name=Auction Arena", "-c", "user.email=arena@localhost",
             "commit", "--no-gpg-sign", "-m", "Save arena checkpoint")
        head = _git(folder, "rev-parse", "HEAD").decode().strip()
        _git(folder, "push", "origin", "HEAD:" + ref)
        with store.connect() as db:
            write(db, TIP, head)
        return f"已上传 {BRANCH} {head[:8]}。"
