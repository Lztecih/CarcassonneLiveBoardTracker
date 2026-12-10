"""Narrator dashboard server.

    .venv/bin/python -m server.app --mode sim --port 8765
    .venv/bin/python -m server.app --mode idle

Other producers (the vision tracker) publish through the same hub:

    from server.app import StateHub, create_app
    hub = StateHub(); app = create_app(hub=hub, mode="idle")
    hub.publish(game.to_state(meta)); hub.set_frame(jpeg_bytes)

`publish` / `set_frame` are safe to call from any thread.
"""
from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import threading

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB_DIR = os.path.join(ROOT, "web")
TILES_JSON = os.path.join(ROOT, "carcassonne", "tiles.json")


class FreshFiles(StaticFiles):
    """The page's files, checked with the server on every load: an edited script is never
    served stale from the browser's cache."""

    async def get_response(self, path, scope):
        r = await super().get_response(path, scope)
        r.headers["Cache-Control"] = "no-cache"
        return r


class StateHub:
    """Holds the latest state (and camera frame) and fans states out to WebSocket clients."""

    def __init__(self, queue_size: int = 32):
        self.state: dict | None = None
        self.state_text: str | None = None
        self.frame: bytes | None = None
        self.board: bytes | None = None          # camera straightened + cropped to the board
        self.board_meta: dict | None = None
        self._queues: set[asyncio.Queue] = set()
        self._loop: asyncio.AbstractEventLoop | None = None
        self._lock = threading.Lock()
        self._queue_size = queue_size

    def bind_loop(self, loop: asyncio.AbstractEventLoop):
        self._loop = loop

    def publish(self, state: dict) -> None:
        text = json.dumps(state)
        with self._lock:
            self.state, self.state_text = state, text
            queues = list(self._queues)
        loop = self._loop
        if loop is None:
            return
        try:
            running = asyncio.get_running_loop()
        except RuntimeError:
            running = None
        for q in queues:
            if running is loop:
                self._put(q, text)
            else:
                loop.call_soon_threadsafe(self._put, q, text)

    @staticmethod
    def _put(q: asyncio.Queue, text: str):
        if q.full():   # slow client: drop the oldest state, newest wins
            with contextlib.suppress(asyncio.QueueEmpty):
                q.get_nowait()
        q.put_nowait(text)

    def set_board(self, jpeg: bytes | None, meta: dict | None) -> None:
        with self._lock:
            self.board, self.board_meta = jpeg, meta

    def set_frame(self, jpeg: bytes | None) -> None:
        self.frame = jpeg

    def subscribe(self) -> asyncio.Queue:
        q: asyncio.Queue = asyncio.Queue(maxsize=self._queue_size)
        with self._lock:
            self._queues.add(q)
            text = self.state_text
        if text is not None:
            q.put_nowait(text)
        return q

    def unsubscribe(self, q: asyncio.Queue) -> None:
        with self._lock:
            self._queues.discard(q)


class SimRunner:
    """Drives carcassonne.simulate.play() into a hub (demo mode)."""

    def __init__(self, hub: StateHub, speed: float = 1.5, seed: int = 0, players=("red", "blue")):
        self.hub = hub
        self.speed = speed
        self.seed = seed
        self.players = tuple(players)
        self.running = False
        self._gen = None
        self._task: asyncio.Task | None = None

    def reset(self, seed: int | None = None, players=None):
        from carcassonne.simulate import play
        if seed is not None:
            self.seed = int(seed)
        if players:
            self.players = tuple(players)
        self._gen = play(seed=self.seed, players=self.players, dt=self.speed)
        self.step()

    def step(self) -> bool:
        if self._gen is None:
            self.reset()
            return True
        try:
            state = next(self._gen)
        except StopIteration:
            self.running = False
            return False
        self.hub.publish(state)
        return True

    async def _loop(self):
        while True:
            if self.running:
                if not self.step():
                    self.running = False
            await asyncio.sleep(max(0.05, float(self.speed)))

    def ensure_task(self):
        if self._task is None or self._task.done():
            self._task = asyncio.get_running_loop().create_task(self._loop())

    def stop_task(self):
        if self._task:
            self._task.cancel()

    def status(self) -> dict:
        return {"running": self.running, "speed": self.speed, "seed": self.seed, "players": list(self.players)}


class VisionRunner:
    """Feeds a camera or a recorded game through vision.tracker into the hub.

    Runs in its own thread: OpenCV decoding and the tracker are blocking work.  A
    recorded game is played at `rate` x real time; if the tracker cannot keep up,
    frames are skipped rather than letting the picture fall behind.
    """

    def __init__(self, hub: StateHub, source, config, start: float = 0.0, rate: float = 1.0, is_file: bool = True,
                 make_tracker=None, save: str | None = None):
        # make_tracker(config) -> GameTracker (default: a fresh one; --resume makes it load a saved game)
        # save: folder rewritten at every turn cut (as run_video --save)
        self.hub, self.source, self.config = hub, source, config
        self.make_tracker, self.save = make_tracker, save
        self.start_at, self.rate, self.is_file = float(start), float(rate), is_file
        self.running = True
        self._stop = threading.Event()
        self._restart = threading.Event()
        self._step = 0
        self._thread: threading.Thread | None = None
        self.t = 0.0

    def ensure_thread(self):
        if self._thread is None or not self._thread.is_alive():
            self._stop.clear()
            self._thread = threading.Thread(target=self._run, name="vision", daemon=True)
            self._thread.start()

    def stop(self):
        self._stop.set()

    def reset(self):
        self._restart.set()

    def step(self, frames: int = 8):
        self.running = False
        self._step = frames

    def status(self) -> dict:
        return {"running": self.running, "speed": self.rate, "t": round(self.t, 1), "source": str(self.source)}

    def _waiting_state(self, players, names, source) -> dict:
        from carcassonne.engine import Game
        g = Game(list(players), names=names)
        st = g.to_state({"source": source, "status": "lost"})
        st["board"]["tiles"] = []
        st["board"]["frontier"] = []
        st["insights"] = [{"kind": "bag", "player": None, "cells": [],
                           "text": "Waiting for the start tile to appear on the table."}]
        return st

    def _run(self):
        import time

        import cv2

        from vision.tracker import GameTracker
        cfg = self.config
        while not self._stop.is_set():
            self._restart.clear()
            cap = cv2.VideoCapture(self.source)
            fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
            if self.is_file and self.start_at:
                cap.set(cv2.CAP_PROP_POS_MSEC, self.start_at * 1000)
            tracker = self.make_tracker(cfg) if self.make_tracker else GameTracker(cfg)
            saved = len(tracker.timeline)
            self.hub.publish(self._waiting_state(cfg.players, cfg.names, cfg.source))
            n = 0
            wall0, video0 = time.time(), self.start_at
            last_pub = last_jpg = 0.0
            seq = 0
            self.hub.set_board(None, None)
            while not self._stop.is_set() and not self._restart.is_set():
                if not self.running and self._step <= 0:
                    time.sleep(0.05)
                    wall0, video0 = time.time(), self.t      # do not "catch up" after a pause
                    continue
                ok, frame = cap.read()
                if not ok:
                    if self.is_file:
                        self.running = False
                        time.sleep(0.2)
                        continue
                    time.sleep(0.05)
                    continue
                n += 1
                if self._step > 0:
                    self._step -= 1
                t = self.start_at + n / fps if self.is_file else time.time() - wall0
                self.t = t
                if self.is_file and self.running:
                    ahead = (t - video0) / max(self.rate, 1e-3) - (time.time() - wall0)
                    if ahead > 0:
                        time.sleep(min(ahead, 0.5))
                    elif ahead < -1.0:
                        # behind: drop frames until we are level again
                        skip = int(min(-ahead * self.rate * fps, fps * 5))
                        for _ in range(skip):
                            if not cap.grab():
                                break
                            n += 1
                        continue
                changed = tracker.process(frame, t)
                if self.save and any(e["ev"] == "cut" for e in tracker.timeline[saved:]):
                    try:
                        tracker.save_state(self.save, frame)
                    except Exception as exc:       # a full disk must not stop the live tracking
                        print("save_state failed:", exc, flush=True)
                saved = len(tracker.timeline)
                now = time.time()
                if now - last_jpg > 0.4:
                    ok2, buf = cv2.imencode(".jpg", tracker.annotate(frame), [cv2.IMWRITE_JPEG_QUALITY, 80])
                    if ok2:
                        self.hub.set_frame(buf.tobytes())
                    bv = tracker.board_view(frame)
                    if bv is not None:
                        seq += 1
                        ok3, buf = cv2.imencode(".jpg", bv[0], [cv2.IMWRITE_JPEG_QUALITY, 85])
                        if ok3:
                            self.hub.set_board(buf.tobytes(), dict(bv[1], seq=seq))
                    last_jpg = now
                state = tracker.state()
                if state is not None and (changed or now - last_pub > 1.0):
                    state["meta"]["art"] = tracker.clf.edition
                    state["meta"]["board_view"] = self.hub.board_meta
                    self.hub.publish(state)
                    last_pub = now
            cap.release()


def create_app(hub: StateHub | None = None, mode: str = "idle", speed: float = 1.5, seed: int = 0,
               players=("red", "blue"), vision: VisionRunner | None = None) -> FastAPI:
    hub = hub or StateHub()
    sim = SimRunner(hub, speed=speed, seed=seed, players=players)
    if vision is not None:
        vision.hub = hub

    @contextlib.asynccontextmanager
    async def lifespan(app):
        hub.bind_loop(asyncio.get_running_loop())
        sim.ensure_task()
        if mode == "sim":
            sim.reset()
            sim.running = True
        if vision is not None:
            vision.ensure_thread()
        yield
        sim.stop_task()
        if vision is not None:
            vision.stop()

    app = FastAPI(title="Carcassonne narrator", lifespan=lifespan)
    app.state.hub = hub
    art_cache: dict = {}
    app.state.sim = sim
    if os.path.isdir(WEB_DIR):
        app.mount("/static", FreshFiles(directory=WEB_DIR), name="static")

    @app.get("/")
    async def index():
        page = os.path.join(WEB_DIR, "index.html")
        if os.path.isfile(page):
            return FileResponse(page)
        return HTMLResponse("<p>Carcassonne narrator server is running; web/index.html not built yet.</p>")

    @app.get("/api/state")
    async def get_state():
        if hub.state_text is None:
            return JSONResponse({"detail": "no state published yet"}, status_code=503)
        return Response(hub.state_text, media_type="application/json")

    @app.get("/api/tiles")
    async def get_tiles():
        return FileResponse(TILES_JSON, media_type="application/json")

    @app.get("/frame.jpg")
    async def frame():
        if hub.frame is None:
            return Response(status_code=404)
        return Response(hub.frame, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    @app.get("/board.jpg")
    async def board():
        """Camera view straightened and cropped to the board (see meta.board_view)."""
        if hub.board is None:
            return Response(status_code=204)
        m = hub.board_meta or {}
        return Response(hub.board, media_type="image/jpeg", headers={
            "Cache-Control": "no-store",
            "X-Board-View": json.dumps(m)})

    @app.get("/art/{edition}/{name}")
    async def art(edition: str, name: str):
        """Tile face artwork at rot 0, e.g. /art/c3/D.png.  404 when that edition is not installed."""
        from vision.templates import TYPES, editions_available, face_art
        t = name.split(".")[0]
        if edition not in editions_available() or t not in TYPES:
            return Response(status_code=404)
        if (edition, t) not in art_cache:
            import cv2
            art_cache[(edition, t)] = cv2.imencode(".png", face_art(edition, t))[1].tobytes()
        return Response(art_cache[(edition, t)], media_type="image/png", headers={"Cache-Control": "max-age=86400"})

    @app.get("/api/art")
    async def art_index():
        from vision.templates import editions_available
        return {"editions": editions_available()}

    @app.post("/api/control")
    async def control(body: dict):
        action = body.get("action")
        if vision is not None:
            # Same buttons as the simulator.  "speed" arrives as seconds-per-step from
            # the UI (1.5 = normal); for footage that means 1.5 s -> 1x, 0.75 s -> 2x ...
            if body.get("speed") is not None:
                vision.rate = max(0.1, 1.5 / max(0.05, float(body["speed"])))
            if action == "start":
                vision.running = True
            elif action == "pause":
                vision.running = False
            elif action == "step":
                vision.step()
            elif action == "reset":
                vision.reset()
                vision.running = True
            elif action is not None:
                return JSONResponse({"detail": f"unknown action {action!r}"}, status_code=400)
            return vision.status()
        if "speed" in body and body["speed"] is not None:
            sim.speed = max(0.05, float(body["speed"]))
        if action == "start":
            if sim._gen is None or "seed" in body or "players" in body:
                sim.reset(seed=body.get("seed"), players=body.get("players"))
            sim.running = True
        elif action == "pause":
            sim.running = False
        elif action == "step":
            sim.running = False
            sim.step()
        elif action == "reset":
            sim.running = False
            sim.reset(seed=body.get("seed"), players=body.get("players"))
        elif action is not None:
            return JSONResponse({"detail": f"unknown action {action!r}"}, status_code=400)
        return sim.status()

    @app.websocket("/ws")
    async def ws(websocket: WebSocket):
        await websocket.accept()
        q = hub.subscribe()
        try:
            while True:
                text = await q.get()
                await websocket.send_text(text)
        except (WebSocketDisconnect, RuntimeError):
            pass
        finally:
            hub.unsubscribe(q)

    return app


def main(argv=None):
    import uvicorn
    ap = argparse.ArgumentParser(description="Carcassonne narrator server")
    ap.add_argument("--mode", choices=["sim", "idle", "video", "camera"], default="idle")
    ap.add_argument("--video", default=None, help="recorded game to analyse (mode video)")
    ap.add_argument("--camera", type=int, default=0, help="camera index (mode camera)")
    ap.add_argument("--start", type=float, default=0.0, help="seconds into the video to start from")
    ap.add_argument("--rate", type=float, default=1.0, help="playback speed for a recorded game")
    from vision.run_video import add_args    # tracker flags shared with run_video: roi, players, names, seats, no-cnn, save, det, clock, clock-roi, resume
    add_args(ap)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--speed", type=float, default=1.5, help="seconds per state in sim mode")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    vision = None
    if args.mode in ("video", "camera"):
        from vision.run_video import build_config, make_tracker
        cfg = build_config(args, source=args.mode, error=ap.error)
        source = args.video if args.mode == "video" else args.camera
        if args.mode == "video" and not (source and os.path.isfile(source)):
            ap.error("--mode video needs --video PATH to an existing file")
        vision = VisionRunner(None, source, cfg, start=args.start, rate=args.rate, is_file=args.mode == "video",
                              make_tracker=lambda c: make_tracker(args, c), save=args.save)
    app = create_app(mode=args.mode, speed=args.speed, seed=args.seed, players=tuple(args.players.split(",")),
                     vision=vision)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
