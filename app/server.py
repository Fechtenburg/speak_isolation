"""Local web page for speak isolation. Listens on this computer only."""

import argparse
import json
import math
import re
import shutil
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse

import numpy as np

from engine import IsolationError
from job import Job
from transcript import to_srt, to_txt

APP = Path(__file__).parent
WORK = APP.parent / "work"
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--port", type=int, default=8765)
parser.add_argument("--no-browser", action="store_true")
options = parser.parse_args()
PORT = options.port
HOSTS = {f"127.0.0.1:{PORT}", f"localhost:{PORT}"}

jobs = {}
one_at_a_time = threading.Lock()


def new_job():
    # only the latest recording is kept; finished work files are large
    for key in [k for k, j in jobs.items() if j.state != "working"]:
        shutil.rmtree(jobs.pop(key).folder, ignore_errors=True)
    key = str(max(map(int, jobs), default=0) + 1) if jobs else str(np.random.randint(1e9))
    folder = WORK / key
    folder.mkdir(parents=True)
    jobs[key] = Job(folder)
    return key


def in_turn(work):
    """Run heavy work in the background, one piece at a time to fit in memory."""
    def wait_and_work():
        with one_at_a_time:
            work()
    threading.Thread(target=wait_and_work, daemon=True).start()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, *args):
        pass

    def reply(self, body, status=200, kind="application/json"):
        if not isinstance(body, bytes):
            body = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def fail(self, message, status=400):
        self.close_connection = True
        self.reply({"error": message}, status)

    def handle_request(self):
        # other web sites open in the browser must not reach this server
        origin = self.headers.get("Origin")
        if self.headers.get("Host") not in HOSTS or (origin and urlparse(origin).netloc not in HOSTS):
            return self.fail("Not allowed", 403)
        url = urlparse(self.path)
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        if self.command == "GET" and url.path == "/":
            return self.reply((APP / "web" / "index.html").read_bytes(), kind="text/html; charset=utf-8")
        if self.command == "POST" and url.path == "/api/jobs":
            return self.reply({"id": new_job()})
        match = re.fullmatch(r"/api/jobs/(\d+)(?:/(\w+))?", url.path)
        job = jobs.get(match[1]) if match else None
        if not job:
            return self.fail("Not found", 404)
        action = (self.command, match[2])
        try:
            if action == ("GET", None):
                return self.reply({"state": job.state, "step": job.step, "progress": job.progress,
                                   "error": job.error, "info": job.info, "transcript": job.transcript})
            if self.command == "PUT" and match[2] in ("mix", "reference") and job.state == "waiting":
                return self.upload(job, match[2], query.get("name", "file"))
            if action == ("POST", "start") and job.state == "waiting" and "mix" in job.files:
                job.state = "working"
                in_turn(job.run)
                return self.reply({})
            if job.state == "ready":
                if action == ("GET", "sound"):
                    start = max(0, int(query["start"]))
                    stop = min(len(job.mix), start + min(int(query["count"]), 480_000))
                    data = np.concatenate(job.tracks(start, stop), axis=1).T  # planar
                    return self.reply(data.astype("<f4").tobytes(), kind="application/octet-stream")
                if action == ("POST", "export"):
                    body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                    gains = [float(g) for g in body["gains"]]
                    if len(gains) != 3 or not all(math.isfinite(g) and 0 <= g <= 1000 for g in gains):
                        return self.fail("Bad gains")
                    job.exported = job.export(gains)
                    return self.reply({"name": job.exported[1]})
                if action == ("POST", "transcript") and job.transcript["state"] in ("none", "failed"):
                    job.transcript = {"state": "working"}
                    in_turn(job.transcribe)
                    return self.reply({})
                if action == ("GET", "transcript") and job.transcript["state"] == "ready":
                    kind = query["format"]
                    text = {"srt": to_srt, "txt": to_txt}[kind](job.transcript["cues"])
                    path = job.folder / f"transcript.{kind}"
                    path.write_text(text, encoding="utf-8")
                    return self.download(path, f"{Path(job.names['mix']).stem}.{kind}")
                if action == ("GET", "file") and hasattr(job, "exported"):
                    return self.download(*job.exported)
        except (KeyError, ValueError) as error:
            return self.fail(f"Bad request: {error}")
        except IsolationError as error:
            return self.fail(str(error), 500)
        return self.fail("Not possible right now", 409)

    do_GET = do_POST = do_PUT = handle_request

    def upload(self, job, role, name):
        left = int(self.headers["Content-Length"])
        if left > shutil.disk_usage(WORK).free:
            return self.fail("Not enough free disk space for this file.", 507)
        with open(job.add(role, name), "wb") as f:
            while left:
                data = self.rfile.read(min(left, 1 << 20))
                if not data:
                    raise ValueError("upload was cut off")
                f.write(data)
                left -= len(data)
        self.reply({})

    def download(self, path, name):
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(path.stat().st_size))
        self.send_header("Content-Disposition", f"attachment; filename*=UTF-8''{quote(name)}")
        self.end_headers()
        with open(path, "rb") as f:
            shutil.copyfileobj(f, self.wfile, 1 << 20)


if __name__ == "__main__":
    try:
        server = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    except OSError:
        sys.exit(f"Port {PORT} is in use. Is Speak Isolation already running? http://127.0.0.1:{PORT}")
    shutil.rmtree(WORK, ignore_errors=True)  # leftovers from the last run
    WORK.mkdir()
    print(f"Speak Isolation: http://127.0.0.1:{PORT}  (Ctrl+C to stop)")
    if not options.no_browser:
        webbrowser.open(f"http://127.0.0.1:{PORT}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        shutil.rmtree(WORK, ignore_errors=True)
