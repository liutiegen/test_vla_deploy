"""Small helpers shared by the pipeline entrypoints: logging + status records.

A stage that produces no status record is indistinguishable from a stage that
never ran, so every entrypoint writes ``status.json`` on *every* exit path.
"""
from __future__ import annotations

import json
import os
import sys
import time
import traceback


def log(msg: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def write_json(path: str, obj) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=str)
    os.replace(tmp, path)


class Status:
    """Write status.json for a run so the aggregation stage can tell
    'failed' from 'never ran'."""

    def __init__(self, out_dir: str, stage: str):
        self.path = os.path.join(out_dir, "status.json")
        self.stage = stage
        self.t0 = time.time()
        self.data = {"stage": stage, "state": "running", "started": time.time()}

    def update(self, **kw) -> None:
        self.data.update(kw)
        self.data["elapsed_s"] = round(time.time() - self.t0, 1)
        write_json(self.path, self.data)

    def ok(self, **kw) -> None:
        self.data.update(state="ok", **kw)
        self.update()

    def fail(self, exc: BaseException) -> None:
        self.data.update(state="error", error=f"{type(exc).__name__}: {exc}",
                         traceback=traceback.format_exc()[-4000:])
        self.update()
        log(f"FAILED: {exc}")
        traceback.print_exc()


def fatal(msg: str) -> None:
    print(f"FATAL: {msg}", file=sys.stderr, flush=True)
    raise SystemExit(2)