"""Local or LAN server for the original auction simulator."""

import argparse
from errno import EADDRINUSE
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import re
from random import Random
from secrets import choice, token_urlsafe
from shutil import copyfileobj
import socket
from threading import Lock, Thread, Timer
from urllib.parse import urlsplit
import webbrowser

from arena.service import Arena
from battle import BattleConfig, BattleJob, KIT_PRESET, ROLE_PRESET
from bots import LEARNED_VERSIONS, WEB_MODES
from bots.bid_policy import safe_bid_policy
from bots.learned import safe_estimator
from effects import CATEGORY, PACKS, ROLES, instrument_info
from game import Seat
from room import Room
from warehouse import WarehouseFactory, load_model


HERE = Path(__file__).resolve().parent
REPORT_DIR = HERE / "build" / "battle-reports"
ROOM_RECORD_DIR = HERE / "build" / "room-records"
PAGE = HERE / "index.html"
CATALOG_LINKS = HERE / "catalog_links.json"
REFERENCE_CATALOG = "https://ddangcalc.com/zh/items/"
ART_DIR = HERE / "art"
STATIC = {
    "/arena.html": ("arena.html", "text/html; charset=utf-8"),
    "/benchmark.html": ("benchmark.html", "text/html; charset=utf-8"),
    "/benchmark.css": ("benchmark.css", "text/css; charset=utf-8"),
    "/benchmark.js": ("benchmark.js", "text/javascript; charset=utf-8"),
    "/arena.css": ("arena.css", "text/css; charset=utf-8"),
    "/arena.js": ("arena.js", "text/javascript; charset=utf-8"),
    "/arena/MODELS.md": ("arena/MODELS.md", "text/plain; charset=utf-8"),
    "/arena/TRANSFER.md": ("arena/TRANSFER.md", "text/plain; charset=utf-8"),
    "/auction_engine/README.md": ("../auction_engine/README.md", "text/plain; charset=utf-8"),
    "/bot-battle": ("bot-battle.html", "text/html; charset=utf-8"),
    "/bot-battle.js": ("bot-battle.js", "text/javascript; charset=utf-8"),
    "/test-settings.js": ("test-settings.js", "text/javascript; charset=utf-8"),
    "/app.css": ("app.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
}
CODE_ALPHABET = "23456789ABCDEFGHJKLMNPQRSTUVWXYZ"


def atlas_art(atlases, placement):
    if placement is None:
        return None
    sheet, column, row = placement
    atlas = atlases[sheet]
    left, top, right, bottom = atlas["crop_boxes"][row * atlas.get("columns", 5) + column]
    width, height = right - left, bottom - top
    return {
        "src": "/art/" + atlas["file"],
        "ratio": width / height,
        "size": [atlas["width"] / width * 100, atlas["height"] / height * 100],
        "position": [left / (atlas["width"] - width) * 100, top / (atlas["height"] - height) * 100],
    }


class AuctionServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = not hasattr(socket, "SO_EXCLUSIVEADDRUSE")

    def __init__(self, address, seed=None):
        self.rooms = {}
        self.battles = {}
        self.battle_lock = Lock()
        self.factory = WarehouseFactory()
        # Load every deployable training checkpoint now, so a broken or
        # mismatched file is reported at startup and never blocks Ready.
        for mode in WEB_MODES:
            if mode not in LEARNED_VERSIONS:
                continue
            version = LEARNED_VERSIONS[mode]
            safe_estimator(version.value)
            if version.bid:
                safe_bid_policy(version.bid, version.value)
        items = load_model()["items"]
        references = json.loads(CATALOG_LINKS.read_text(encoding="utf-8"))
        index = ART_DIR / "index.json"
        art = json.loads(index.read_text(encoding="utf-8")) if index.exists() else {"items": {}, "atlases": {}}
        self.art_files = {"/art/" + atlas["file"]: ART_DIR / atlas["file"] for atlas in art["atlases"].values()}
        self.instrument_art = {
            name: atlas_art(art["atlases"], placement) for name, placement in art.get("instruments", {}).items()
        }
        self.catalog = [
            {**{k: item[k] for k in ("id", "name", "quality", "value", "w", "h", "weight")},
             "category": CATEGORY[item["category"]],
             "reference_url": REFERENCE_CATALOG + references[item["name"]] if item["name"] in references else None,
             "art": atlas_art(art["atlases"], art["items"].get(item["name"]))}
            for item in items
        ]
        self.rng = Random(seed)
        self.lock = Lock()
        super().__init__(address, Handler)
        self.arena = Arena()

    def server_close(self):
        if hasattr(self, "arena"):
            self.arena.close()
        super().server_close()

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

    def new_room(self, bots, save_records=False):
        while True:
            code = "".join(choice(CODE_ALPHABET) for _ in range(5))
            if code not in self.rooms:
                records_path = ROOM_RECORD_DIR / f"{code}-{token_urlsafe(8)}.json" if save_records else None
                room = Room(code, bots, records_path=records_path, arena_store=self.arena.store)
                self.rooms[code] = room
                return room

    def start_battle(self, config):
        with self.battle_lock:
            if any(job.view()["status"] == "running" for job in self.battles.values()):
                raise ValueError("已有一场 Bot 对战正在运行，请等它结束后再试。")
            if len(self.battles) >= 8:
                del self.battles[next(iter(self.battles))]
            token = token_urlsafe(24)
            report_path = REPORT_DIR / f"{token}.json" if config.save_report else None
            job = BattleJob(config, report_path)
            self.battles[token] = job
            Thread(target=job.run, args=(self.factory,), daemon=True).start()
        return {"id": token, **job.view()}

    def battle(self, token):
        with self.battle_lock:
            return self.battles.get(token)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass

    def respond(self, payload, status=200):
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send(status, "application/json; charset=utf-8", data)

    def send(self, status, content_type, data, cache="no-store"):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.end_headers()
        self.wfile.write(data)

    def body(self, limit=4096):
        length = int(self.headers.get("Content-Length", 0))
        if not 0 < length <= limit:
            raise ValueError("无效请求体。")
        data = json.loads(self.rfile.read(length))
        if not isinstance(data, dict):
            raise ValueError("无效请求体。")
        return data

    def download_report(self, token):
        if not re.fullmatch(r"[A-Za-z0-9_-]{32}", token):
            self.respond({"error": "找不到对战报告。"}, 404)
            return
        path = REPORT_DIR / f"{token}.json"
        try:
            source = path.open("rb")
        except FileNotFoundError:
            self.respond({"error": "找不到对战报告。"}, 404)
            return
        with source:
            self.send_response(200)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(path.stat().st_size))
            self.send_header("Content-Disposition", f'attachment; filename="battle-{token}.json"')
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.end_headers()
            copyfileobj(source, self.wfile)

    def room(self, code):
        room = self.server.rooms.get(code.upper())
        if room is None:
            raise ValueError("找不到房间。")
        return room

    def session(self, room):
        token = self.headers.get("Authorization", "").removeprefix("Bearer ")
        if token not in room.credentials:
            raise PermissionError("登录凭据无效。")
        return room.credentials[token]

    def do_GET(self):
        path = urlsplit(self.path).path
        if path.startswith("/api/arena/"):
            self.server.arena.handle(self)
            return
        if path == "/":
            self.send(200, "text/html; charset=utf-8", PAGE.read_bytes())
            return
        if path in STATIC:
            filename, media = STATIC[path]
            asset = HERE / filename
            if asset.is_file():
                self.send(200, media, asset.read_bytes())
            else:
                self.respond({"error": "找不到资源。"}, 404)
            return
        if path in self.server.art_files:
            asset = self.server.art_files[path]
            if asset.is_file():
                self.send(200, "image/webp", asset.read_bytes(), "public, max-age=86400, immutable")
            else:
                self.respond({"error": "找不到图片。"}, 404)
            return
        if path == "/favicon.ico":
            self.send(204, "image/x-icon", b"")
            return
        if path == "/api/options":
            available = {**WEB_MODES, **self.server.arena.store.options()}
            modes = [{"id": key, "name": name, "detail": detail}
                     for key, (name, detail) in available.items()]
            self.respond({"roles": [{"id": key, "name": name, "skill": skill, "detail": detail}
                                    for key, (name, skill, detail) in ROLES.items()],
                          "bot_modes": modes, "battle_modes": modes,
                          "battle_presets": {"role": ROLE_PRESET, "kit": KIT_PRESET},
                          "packs": [{"id": key, "name": name, "fee": sum(t[-1] for t in tools),
                                     "tools": [{**instrument_info(t), "art": self.server.instrument_art.get(t[0])}
                                               for t in tools]}
                                    for key, (name, tools) in PACKS.items()]})
            return
        if path == "/api/catalog":
            self.respond(self.server.catalog)
            return
        parts = path.strip("/").split("/")
        if len(parts) == 4 and parts[:2] == ["api", "bot-battles"] and parts[3] == "report":
            self.download_report(parts[2])
            return
        if len(parts) == 3 and parts[:2] == ["api", "bot-battles"]:
            job = self.server.battle(parts[2])
            if job is not None:
                self.respond(job.view())
            else:
                self.respond({"error": "找不到这场 Bot 对战。"}, 404)
            return
        if parts[:2] == ["api", "rooms"] and (len(parts) == 3 or (len(parts) == 4 and parts[3] == "records")):
            try:
                with self.server.lock:
                    room = self.room(parts[2])
                    index = self.session(room)
                    snapshot = room.records_view() if len(parts) == 4 else room.view(index)
                self.respond(snapshot)
            except PermissionError as error:
                self.respond({"error": str(error)}, 403)
            except ValueError as error:
                self.respond({"error": str(error)}, 404)
            return
        self.respond({"error": "找不到页面。"}, 404)

    def do_POST(self):
        if urlsplit(self.path).path.startswith("/api/arena/"):
            self.server.arena.handle(self)
            return
        try:
            parts = urlsplit(self.path).path.strip("/").split("/")
            data = self.body()
            if parts == ["api", "bot-battles"]:
                config = BattleConfig.parse(data, arena_store=self.server.arena.store)
                if any(bot.strategy not in WEB_MODES and not bot.strategy.startswith("arena:") for bot in config.bots):
                    raise ValueError("请选择网页提供的 Bot 策略。")
                snapshot = self.server.start_battle(config)
            elif len(parts) == 4 and parts[:2] == ["api", "bot-battles"] and parts[3] == "cancel":
                job = self.server.battle(parts[2])
                if job is None:
                    self.respond({"error": "找不到这场 Bot 对战。"}, 404)
                    return
                job.stop.set()
                snapshot = job.view()
            else:
                with self.server.lock:
                    snapshot = self.dispatch(parts, data)
            self.respond(snapshot)
        except PermissionError as error:
            self.respond({"error": str(error)}, 403)
        except (ValueError, TypeError) as error:
            self.respond({"error": str(error)}, 400)

    def dispatch(self, path, data):
        factory, rng = self.server.factory, self.server.rng
        if path == ["api", "rooms"] or (len(path) == 4 and path[:2] == ["api", "rooms"] and path[3] == "join"):
            name = data.get("name")
            if not isinstance(name, str) or not 0 < len(name.strip()) <= 20:
                raise ValueError("请输入 1–20 个字符的昵称。")
            if path == ["api", "rooms"]:
                bots = data.get("bots")
                if type(bots) is not int or not 0 <= bots <= 3:
                    raise ValueError("Bot 数量必须在 0 到 3 之间。")
                save_records = data.get("save_records", False)
                if type(save_records) is not bool:
                    raise ValueError("无效的对局记录保存选项。")
                room = self.server.new_room(bots, save_records)
            else:
                room = self.room(path[2])
            token = room.add(Seat(name.strip(), next(iter(ROLES))))
            return {"token": token, "state": room.view(room.credentials[token])}
        if len(path) == 4 and path[:2] == ["api", "rooms"]:
            room = self.room(path[2])
            index = self.session(room)
            action = path[3]
            if action == "leave":
                room.remove(index)
                if not room.credentials:
                    del self.server.rooms[room.code]
                return {"left": True}
            if action == "ready":
                room.prepare(index, data, factory, rng)
                return room.view(index)
            if room.game is None:
                raise ValueError("等待其他玩家加入。")
            if data.get("match") != room.match or data.get("round") != room.game.round:
                raise ValueError("回合已经更新，请刷新后再提交。")
            if action == "bid":
                room.bid(index, data.get("amount"))
            elif action == "instrument":
                room.game.use_instrument(index, data.get("slot"))
            elif action == "again":
                if not room.is_host(index) or room.game.result is None:
                    raise ValueError("房主可在结算后开始下一局。")
                room.rematch()
                index = self.session(room)
            else:
                raise ValueError("未知操作。")
            return room.view(index)
        raise ValueError("未知操作。")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, help="Default: 8765, or an available port if 8765 is already in use.")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--open", action="store_true", help="Open the local game in a browser.")
    args = parser.parse_args()
    from auction_engine import native
    native()
    try:
        server = AuctionServer((args.host, 8765 if args.port is None else args.port), args.seed)
    except OSError as error:
        if args.port is not None or error.errno not in (EADDRINUSE, 10048, 10013):
            raise
        print("端口 8765 已在使用，为本次启动选择一个新端口。", flush=True)
        server = AuctionServer((args.host, 0), args.seed)
    with server:
        port = server.server_address[1]
        url = f"http://127.0.0.1:{port}/"
        print(f"拍卖实验室已启动 {url}", flush=True)
        if args.host != "127.0.0.1":
            print(f"监听 {args.host}:{port}，局域网玩家可访问主机的局域网地址。", flush=True)
            print(f"仅向可信组员提供竞技场管理口令（可运行模型代码） {server.arena.key}", flush=True)
        if args.open:
            opener = Timer(0.1, webbrowser.open, args=(url,))
            opener.daemon = True
            opener.start()
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
