"""Local admin endpoints and a single process queue for the training arena."""

from ipaddress import ip_address
from importlib.util import find_spec
import logging
import os
from pathlib import Path
from secrets import compare_digest, token_urlsafe
import subprocess
import sys
from threading import Lock, Thread
from urllib.parse import parse_qsl, urlsplit

from . import management
from .schedule import members
from .store import BUSY, ROOT, Store

SIM = Path(__file__).resolve().parents[1]


def running(pid):
    if not pid:
        return False
    if os.name == "nt":
        import ctypes
        kernel = ctypes.windll.kernel32
        kernel.OpenProcess.restype = ctypes.c_void_p
        handle = kernel.OpenProcess(0x1000, False, pid)
        if not handle:
            return False
        kernel.CloseHandle(ctypes.c_void_p(handle))
        return True
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


class Arena:
    def __init__(self, store=None):
        first_launch = store is None and not (ROOT / "index.sqlite3").exists()
        self.store = store or Store()
        from .league import Benchmark
        self.benchmark = Benchmark(self.store)
        if first_launch and find_spec("torch") and find_spec("numpy"):
            from .roster import install
            install(self.store)
        self.key = os.environ.get("AUCTION_ARENA_KEY") or token_urlsafe(18)
        self.lock = Lock()
        self.worker = None
        self.stopping = False
        with self.store.edit() as (_, world):
            for job in world["jobs"]:
                if job["status"] == "running" and not running(job.get("pid")):
                    job.update(status="paused", request=None, error="服务器曾中断，可以从上个批次继续。")
        self.wake()

    def wake(self):
        if not self.worker or not self.worker.is_alive():
            self.worker = Thread(target=self.dispatch, name="arena-queue", daemon=True)
            self.worker.start()

    def close(self):
        with self.lock:
            if self.benchmark.busy():
                self.benchmark.stop.set()
                self.benchmark.pause.set()
            self.stopping = True
            worker = self.worker
            if worker:
                with self.store.edit() as (_, world):
                    for job in world["jobs"]:
                        if job["status"] == "running" and not job.get("request"):
                            job["request"] = "pause"
        if worker:
            worker.join(timeout=10)

    def dispatch(self):
        while True:
            with self.lock, self.store.edit() as (db, world):
                job = next((task for task in reversed(world["jobs"]) if task["status"] in BUSY), None)
                if self.stopping or not job or job["status"] != "queued":
                    self.worker = None
                    return
                # Rollback can retire or reinstate a bot while a later job waits.
                if job["roster"] != members(world, job["pool"]):
                    job.update(status="failed", error="回溯后参赛名单已变，请按新名单创建任务。")
                    management.finish(db, world, job)
                    continue
                job_id = job["id"]
                try:
                    proc = subprocess.Popen(
                        [sys.executable, "-B", "-m", "arena.worker", str(self.store.root.resolve()), job_id],
                        cwd=SIM, stdin=subprocess.DEVNULL,
                        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
                except OSError as error:
                    job.update(status="failed", error=str(error))
                    continue
                job.update(status="running", request=None, pid=proc.pid)
            proc.wait()
            with self.lock, self.store.edit() as (_, world):
                for task in world["jobs"]:
                    if task["id"] == job_id and task["status"] == "running":
                        task.update(status="paused", error="训练进程中断，进度已保留至上个批次。")

    def post(self, route, data, checkpoint=None):
        with self.lock:
            if route == "benchmark":
                return self.benchmark.control(data)
            if self.benchmark.busy() and route in ("jobs", "control", "import", "sync", "bot", "evolve"):
                raise ValueError("请先结束本地排行榜评测。")
            if route == "upload":
                management.upload(self.store, data, checkpoint)
            elif route in ("import", "sync"):
                from .transfer import restore_zip, sync
                self.check_transfer()
                if route == "sync":
                    message = sync(self.store, data.get("action"))
                    return {"ok": True, "message": message}
                restore_zip(self.store, data)
            else:
                with self.store.edit() as (db, world):
                    if route == "jobs":
                        management.enqueue(world, data)
                    elif route == "control":
                        management.control(db, world, data)
                    elif route == "bot":
                        management.manage_bot(db, world, data)
                    elif route == "evolve":
                        management.evolve(self.store, world, data)
                    elif route == "weights":
                        world["weights"] = {key: management.coefficient(data, key) for key in world["weights"]}
                    else:
                        raise ValueError("未知操作。")
            if route in ("jobs", "control"):
                self.wake()
            elif route in ("upload", "bot", "evolve"):
                self.store.collect()
            return {"ok": True}

    def check_transfer(self):
        if any(j["status"] == "running" for j in self.store.load()["jobs"]):
            raise ValueError("请先暂停训练并等待当前批次保存完毕。")

    def handle(self, handler):
        url = urlsplit(handler.path)
        route = url.path.removeprefix("/api/arena/")
        try:
            host = handler.headers.get("Host", "")
            origin = handler.headers.get("Origin")
            if origin and urlsplit(origin).netloc != host:
                raise PermissionError("请从拍卖实验室页面发起操作。")
            local = (ip_address(handler.client_address[0]).is_loopback
                     and urlsplit("//" + host).hostname in ("localhost", "127.0.0.1", "::1"))
            editable = local or compare_digest(self.key.encode(), handler.headers.get("X-Arena-Key", "").encode())
            if route in ("export", "import", "sync") and not local:
                raise PermissionError("迁移操作请在训练主机使用 127.0.0.1 打开。")
            if route in ("benchmark", "catalog", "benchmark-zip") and not local:
                raise PermissionError("请在本机使用 127.0.0.1 访问本地评测。")
            if handler.command == "GET":
                if route == "benchmark":
                    handler.respond(self.benchmark.snapshot())
                    return
                if route == "catalog":
                    from .league import catalog
                    handler.respond({"models": [dict(id=k, name=v.name, group=v.group)
                                                for k, v in catalog(self.store).items()]})
                    return
                if route == "bot-export":
                    if not editable:
                        raise PermissionError("请先输入管理口令再导出 Bot。")
                    from .bundle import export_bot
                    with self.lock:
                        payload = export_bot(self.store, dict(parse_qsl(url.query)).get("id"))
                    handler.send(200, "application/zip", payload)
                    return
                if route == "export":
                    from .transfer import export_zip
                    with self.lock:
                        self.check_transfer()
                        payload = export_zip(self.store)
                    handler.send(200, "application/zip", payload)
                    return
                result = management.view(self.store, route, dict(parse_qsl(url.query)))
                if route == "state":
                    result.update(local=local, editable=editable)
            else:
                if not editable:
                    raise PermissionError("请先输入训练主机的管理口令。")
                if route == "benchmark-zip":
                    from .league import ranking_zip
                    if handler.headers.get_content_type() != "application/json":
                        raise ValueError("请提交排行榜导出数据。")
                    handler.send(200, "application/zip", ranking_zip(handler.body(limit=32 * 1024**2)))
                    return
                if route == "upload" and handler.headers.get_content_type() == "application/octet-stream":
                    from .bundle import read_upload
                    size = int(handler.headers.get("Content-Length", 0))
                    with read_upload(handler.rfile, size) as (data, checkpoint):
                        result = self.post(route, data, checkpoint)
                    handler.respond(result)
                    return
                if route == "import":
                    size = int(handler.headers.get("Content-Length", 0))
                    if not 0 < size <= 2**31:
                        raise ValueError("请选择有效的训练检查点。")
                    data = handler.rfile.read(size)
                else:
                    if handler.headers.get_content_type() != "application/json":
                        raise ValueError("请提交 JSON。")
                    data = handler.body(limit=2 * 1024 * 1024)
                result = self.post(route, data)
            handler.respond(result)
        except PermissionError as error:
            handler.respond({"error": str(error)}, 403)
        except (ValueError, TypeError, KeyError, SyntaxError, ImportError) as error:
            handler.respond({"error": str(error)[:600]}, 400)
        except Exception as error:
            logging.exception("Arena operation failed")
            handler.respond({"error": str(error)[:600] or "竞技场操作失败。"}, 500)
