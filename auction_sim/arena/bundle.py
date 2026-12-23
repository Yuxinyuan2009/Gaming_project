"""Exchange one custom Bot without copying the arena database or changing other Bots."""

from contextlib import contextmanager
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from tempfile import SpooledTemporaryFile
from zipfile import BadZipFile, ZipFile

from .release import ENTRIES
from .store import read

MAX_META = 2 * 1024**2
MAX_WEIGHTS = 512 * 1024**2
MAX_PACKAGE = MAX_WEIGHTS + MAX_META + 4096
SOURCES = ("model.py", "config.json")
AUTHOR_TAG = b"auction-arena-author="


def export_bot(store, key):
    # Hold the same DB lock used by Store.collect until all snapshot bytes are read.
    with store.connect() as db:
        world = read(db, "world")
        bot = world["bots"].get(key)
        if not bot or bot["builtin"]:
            raise ValueError("仅支持导出已上传的 Bot。")
        folder = store.model_folder(bot)
        weights = store.weights / bot["weight"]
        if weights.stat().st_size > MAX_WEIGHTS:
            raise ValueError("单个 Bot 权重超过 512 MiB，请使用整库迁移。")
        blob = weights.read_bytes()
        if sha256(blob).hexdigest() != weights.stem:
            raise ValueError("权重文件校验失败。")
        output = BytesIO()
        with ZipFile(output, "w") as archive:
            owner = int(bot["model"].split("-")[0])
            if owner:
                archive.comment = AUTHOR_TAG + str(owner).encode("ascii")
            for name in SOURCES:
                source = (folder / name).read_bytes()
                if name == "config.json" and (bot.get("singleton") or key in ENTRIES):
                    config = json.loads(source)
                    if bot.get("singleton"):
                        config["arena_trainable"] = False
                    if key in ENTRIES and world["models"][bot["model"]].get("numberedRelease"):
                        config["arena_release"] = key
                    source = json.dumps(config, ensure_ascii=False).encode()
                archive.writestr(name, source)
            archive.writestr("weights.pt", blob)
        return output.getvalue()


def _copy(stream, dest, size):
    while size:
        block = stream.read(min(size, 1024**2))
        if not block:
            raise ValueError("参数文件传输不完整，请重新上传。")
        dest.write(block)
        size -= len(block)
    dest.seek(0)


def _unpack(bundle, dest):
    # Read only these three members, never extract user-supplied paths.
    try:
        with ZipFile(bundle) as archive:
            names = archive.namelist()
            if len(names) != 3 or set(names) != {*SOURCES, "weights.pt"}:
                raise ValueError("请选择「导出 Bot」生成的单 Bot ZIP。整库检查点请用「迁移续训」。")
            size = archive.getinfo("weights.pt").file_size
            if not 0 < size <= MAX_WEIGHTS or sum(archive.getinfo(n).file_size for n in SOURCES) > MAX_META:
                raise ValueError("Bot 文件为空或超过大小限制。")
            files = {name: archive.read(name).decode("utf-8-sig") for name in SOURCES}
            with archive.open("weights.pt") as weights:
                _copy(weights, dest, size)
            tag = archive.comment
            author = int(tag[-1:]) if tag in {AUTHOR_TAG + str(i).encode("ascii") for i in range(1, 5)} else None
            return files, author
    except (BadZipFile, RuntimeError, EOFError) as error:
        raise ValueError("无法读取单 Bot ZIP 文件。") from error


@contextmanager
def read_upload(stream, length):
    """One UTF-8 JSON line, then raw binary. Large files spill to disk instead of base64."""
    if not 0 < length <= MAX_META + MAX_PACKAGE + 1:
        raise ValueError("上传大小无效。参数文件上限为 512 MiB。")
    header = stream.readline(min(length, MAX_META + 1))
    if not header.endswith(b"\n"):
        raise ValueError("缺少上传信息或模型源码和配置超过 2 MiB。")
    data = json.loads(header)
    if not isinstance(data, dict):
        raise ValueError("模型上传信息格式错误。")
    ext = Path(str(data.get("checkpointName", ""))).suffix.lower()
    if ext not in (".pt", ".pth", ".zip"):
        raise ValueError("请选择 .pt、.pth 或单 Bot .zip 文件。")
    size = length - len(header)
    if not 0 < size <= (MAX_PACKAGE if ext == ".zip" else MAX_WEIGHTS):
        raise ValueError("参数文件为空或超过 512 MiB。")
    with SpooledTemporaryFile(max_size=8 * 1024**2) as source:
        _copy(stream, source, size)
        if ext == ".zip":
            if data.get("files"):
                raise ValueError("单 Bot ZIP 中已有模型和配置，请勿重复选择。")
            with SpooledTemporaryFile(max_size=8 * 1024**2) as weights:
                data["files"], author = _unpack(source, weights)
                if author is not None:
                    data["owner"] = author
                yield data, weights
        else:
            yield data, source
