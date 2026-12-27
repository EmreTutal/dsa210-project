"""Local labelling tool for the gold standard (standard library only).

Serves one page on 127.0.0.1. The page shows an item, never its platform, behavioural
signals or model labels, and never a running repair rate. Requests must carry the local
Host header (and Origin on writes), so other websites cannot read or write labels.
"""
from __future__ import annotations

import json
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pandas as pd

from . import config, gold
from .items import build_items

PAGE = Path(__file__).with_name("label_app.html")
CODEBOOK = config.REPO_ROOT / "docs" / "codebook.md"
CSP = "default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; connect-src 'self'"
MAX_BODY = 10_000


def make_server(df: pd.DataFrame, sample: pd.DataFrame, store: gold.LabelStore,
                round_: int = 1, port: int = 0) -> ThreadingHTTPServer:
    ids = gold.queue(sample, store, round_)
    items = {item["item_id"]: item for item in build_items(df, ids)}
    split = dict(zip(sample.item_id, sample.split))
    lock = threading.Lock()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # keep the terminal quiet
            pass

        def _send(self, status: int, body: bytes, ctype: str = "application/json") -> None:
            self.send_response(status)
            self.send_header("Content-Type", f"{ctype}; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Security-Policy", CSP)
            self.end_headers()
            self.wfile.write(body)

        def _json(self, status: int, obj: object) -> None:
            self._send(status, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

        def _local(self, write: bool = False) -> bool:
            port_ = self.server.server_address[1]
            hosts = {f"127.0.0.1:{port_}", f"localhost:{port_}"}
            ok = self.headers.get("Host") in hosts
            if ok and write:
                ok = self.headers.get("Origin") in {f"http://{h}" for h in hosts}
            if not ok:
                self._json(403, {"error": "forbidden"})
            return ok

        def do_GET(self):
            if not self._local():
                return
            if self.path == "/":
                self._send(200, PAGE.read_bytes(), "text/html")
            elif self.path == "/codebook":
                self._send(200, CODEBOOK.read_bytes(), "text/plain")
            elif self.path == "/api/queue":
                done = store.latest(round_)
                self._json(200, {
                    "round": round_,
                    "items": [{"id": i, "split": split[i]} for i in ids],
                    "labels": {i: done[i] for i in ids if i in done},
                })
            elif self.path.startswith("/api/item/") and self.path.rsplit("/", 1)[-1] in items:
                self._json(200, items[self.path.rsplit("/", 1)[-1]])
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self):
            if not self._local(write=True):
                return
            length = int(self.headers.get("Content-Length") or 0)
            if self.path != "/api/label" or not 0 < length <= MAX_BODY:
                self._json(404, {"error": "not found"})
                return
            try:
                body = json.loads(self.rfile.read(length))
                if body["item_id"] not in items:
                    raise ValueError("item is not in this queue")
                with lock:
                    record = store.add(body["item_id"], round_, body["category"], body.get("trouble_source"),
                                       body["confidence"], body.get("seconds"))
            except (KeyError, TypeError, ValueError) as err:
                self._json(400, {"error": str(err)})
                return
            self._json(200, record)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def run(df: pd.DataFrame, round_: int = 1, port: int = 8210, open_browser: bool = True) -> None:
    sample, store = gold.usable(gold.load_sample(), df), gold.LabelStore()
    n = len(gold.queue(sample, store, round_))
    if n == 0:
        print("No retest item is due yet: each needs 7 days after its first label.")
        return
    server = make_server(df, sample, store, round_, port)
    url = f"http://127.0.0.1:{server.server_address[1]}/"
    print(f"Labelling round {round_}: {n} items at {url}\nLabels -> {store.path}\nStop with Ctrl+C; progress is saved.")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()
