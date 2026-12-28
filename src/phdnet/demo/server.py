"""Local web page of the demo (standard library only).

    run.ps1 -Gpu -Port 8000 src/phdnet/cli.py demo     then open http://127.0.0.1:8000

The model is loaded once; one file is analysed at a time. Uploads and result images live in a
temporary folder that is removed when the server stops.
"""

from __future__ import annotations

import argparse
import json
import logging
import re
import shutil
import signal
import sys
import tempfile
import threading
import uuid
from collections import OrderedDict
from collections.abc import Sequence
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import cv2

from phdnet.config import ConfigError
from phdnet.demo.analyze import IMAGE_SUFFIXES, AnalysisError, Analyzer
from phdnet.demo.config import (
    DEFAULT_CONFIG,
    DemoConfig,
    Example,
    ExampleList,
    example_mask,
    example_video,
    load_demo_config,
    load_examples,
    resolve,
)
from phdnet.demo.playback import playable_video
from phdnet.extract.jobs import VIDEO_SUFFIXES
from phdnet.paths import ProjectPaths

LOG = logging.getLogger("phdnet.demo")

STATIC = Path(__file__).resolve().parent / "static"
STATIC_FILES = {
    "/": ("index.html", "text/html; charset=utf-8"),
    "/static/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/static/style.css": ("style.css", "text/css; charset=utf-8"),
}
RESULT_FILE = re.compile(r"(frame|mask|overlay|face|facemask|truth)_\d{5}\.(jpg|png)")
MEDIA_TYPES = {".mp4": "video/mp4", ".m4v": "video/mp4", ".mov": "video/mp4", ".webm": "video/webm"}
LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})


@dataclass
class Job:
    folder: Path
    status: str = "running"  # running | done | error
    stage: str = "read"
    done: int = 0
    total: int = 1
    result: dict[str, Any] | None = None
    error: str | None = None
    media: Path | None = None
    truth: dict[str, Any] | None = None

    def state(self, job_id: str) -> dict[str, Any]:
        state = {"job": job_id, "status": self.status, "stage": self.stage, "done": self.done, "total": self.total}
        if self.status == "error":
            state["error"] = self.error
        if self.status == "done":
            state.update(result=self.result, truth=self.truth, media=f"/media/{job_id}" if self.media else None)
        return state


class DemoApp:
    """State shared by the request threads."""

    def __init__(self, analyzer: Any, config: DemoConfig, examples: ExampleList, paths: ProjectPaths, work: Path) -> None:
        self.analyzer = analyzer
        self.config = config
        self.examples = {example.id: example for example in examples.examples}
        self.thumbnails: dict[str, bytes] = {}
        self.paths = paths
        self.work = work
        self.jobs: OrderedDict[str, Job] = OrderedDict()
        self.busy = threading.Lock()  # one analysis at a time; taken by the request, released by the job

    def example_list(self) -> list[dict[str, Any]]:
        """Neutral names only: the real label is sent with the result, not before."""
        items = []
        for number, example in enumerate(self.examples.values(), start=1):
            if example.dataset == "celebdf":
                condition = "Başka veri seti"
            elif example.compression == "c40":
                condition = "Güçlü sıkıştırma"
            else:
                condition = None
            items.append({"id": example.id, "name": f"Örnek {number}", "group": example.group, "condition": condition,
                          "available": self.video_of(example) is not None})
        return items

    def thumbnail(self, example_id: str) -> bytes | None:
        """A small JPEG of the first frame, made once."""
        if example_id not in self.thumbnails:
            example = self.examples.get(example_id)
            video = None if example is None else self.video_of(example)
            if video is None:
                return None
            capture = cv2.VideoCapture(str(video))
            read, frame = capture.read()
            capture.release()
            if not read:
                return None
            height, width = frame.shape[:2]
            frame = cv2.resize(frame, (320, max(1, round(320 * height / width))), interpolation=cv2.INTER_AREA)
            self.thumbnails[example_id] = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 85])[1].tobytes()
        return self.thumbnails[example_id]

    def about(self) -> dict[str, Any]:
        """Measured results of this model on whole test sets, from the reference file of `phdnet reproduce`."""
        path = resolve(self.config.expected, self.paths)
        results = {}
        if path.is_file():
            benchmarks = json.loads(path.read_text(encoding="utf-8"))["benchmarks"]
            results = {name: entry["value"] for name, entry in benchmarks.items() if entry["metric"].startswith("video AUC")}
        model = getattr(self.analyzer.scorer, "model", None)
        return {"results": results, "parameters": sum(p.numel() for p in model.parameters()) if model is not None else None}

    def video_of(self, example: Example) -> Path | None:
        return example_video(example, self.paths)

    def new_job(self) -> tuple[str, Job]:
        job_id = uuid.uuid4().hex
        job = Job(self.work / job_id)
        job.folder.mkdir(parents=True)
        self.jobs[job_id] = job
        while len(self.jobs) > self.config.max_kept_results:
            _, old = self.jobs.popitem(last=False)
            shutil.rmtree(old.folder, ignore_errors=True)
        return job_id, job

    def discard(self, job_id: str) -> None:
        job = self.jobs.pop(job_id, None)
        if job is not None:
            shutil.rmtree(job.folder, ignore_errors=True)

    def start(self, job: Job, source: Path, name: str, convert: bool, mask_video: Path | None = None) -> None:
        """Run the analysis in the background; the caller holds ``busy``."""
        threading.Thread(target=self._run, args=(job, source, name, convert, mask_video), daemon=True).start()

    def _run(self, job: Job, source: Path, name: str, convert: bool, mask_video: Path | None) -> None:
        def progress(stage: str, done: int, total: int) -> None:
            job.stage, job.done, job.total = stage, done, total

        try:
            result = self.analyzer.analyze(source, job.folder, progress, mask_video)
            result["file"] = name
            if convert and result["kind"] == "video":
                progress("convert", 0, 1)
                job.media = playable_video(source, job.folder / "playback.mp4")
            job.result = result
            job.status = "done"
        except AnalysisError as exc:
            job.error, job.status = str(exc), "error"
        except Exception:
            LOG.exception("analysis of %s failed", name)
            job.error, job.status = "Analiz sırasında beklenmeyen bir hata oluştu; ayrıntı sunucu çıktısında.", "error"
        finally:
            self.busy.release()


class DemoServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, address: tuple[str, int], app: DemoApp) -> None:
        super().__init__(address, Handler)
        self.app = app


class Handler(BaseHTTPRequestHandler):
    server: DemoServer
    timeout = 60  # a stalled upload must not hold the analysis lock for ever

    def log_message(self, format: str, *args: Any) -> None:
        LOG.debug(format, *args)

    # --- responses -----------------------------------------------------------------------------

    def _head(self, status: int, content_type: str, length: int, extra: dict[str, str] | None = None) -> None:
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(length))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        for key, value in (extra or {}).items():
            self.send_header(key, value)
        self.end_headers()

    def _json(self, status: int, data: Any) -> None:
        body = json.dumps(data, ensure_ascii=False).encode("utf-8")
        self._head(status, "application/json; charset=utf-8", len(body))
        self.wfile.write(body)

    def _error(self, status: int, message: str) -> None:
        self._json(status, {"error": message})

    def _file(self, path: Path, content_type: str) -> None:
        """Whole file or one byte range (video seeking needs ranges)."""
        try:
            size = path.stat().st_size
            handle = path.open("rb")
        except OSError:
            return self._error(404, "Dosya bulunamadı.")
        with handle:
            start, end = 0, size - 1
            wanted = re.fullmatch(r"bytes=(\d*)-(\d*)", self.headers.get("Range", "").strip())
            if wanted and any(wanted.groups()):
                first, last = wanted.groups()
                if first:
                    start, end = int(first), min(int(last), end) if last else end
                else:
                    start = max(0, size - int(last))
                if start > end:
                    return self._head(416, content_type, 0, {"Content-Range": f"bytes */{size}"})
                self._head(206, content_type, end - start + 1, {"Content-Range": f"bytes {start}-{end}/{size}", "Accept-Ranges": "bytes"})
            else:
                self._head(200, content_type, size, {"Accept-Ranges": "bytes"})
            handle.seek(start)
            left = end - start + 1
            while left > 0:
                chunk = handle.read(min(left, 1 << 20))
                if not chunk:
                    break
                self.wfile.write(chunk)
                left -= len(chunk)

    def _local(self) -> bool:
        """Refuse other host names (DNS rebinding) and requests made by pages of other sites."""
        host = self.headers.get("Host", "")
        if urlsplit(f"//{host}").hostname not in LOCAL_HOSTS:
            return False
        origin = self.headers.get("Origin")
        return origin is None or urlsplit(origin).netloc == host

    # --- routes --------------------------------------------------------------------------------

    def do_GET(self) -> None:
        try:
            self._get(urlsplit(self.path).path)
        except ConnectionError:
            pass  # the browser drops video requests while seeking

    def _get(self, path: str) -> None:
        app = self.server.app
        if not self._local():
            return self._error(403, "Bu sayfa yalnızca bu bilgisayardan açılabilir.")
        if path in STATIC_FILES:
            name, content_type = STATIC_FILES[path]
            return self._file(STATIC / name, content_type)
        if path == "/api/examples":
            return self._json(200, {"examples": app.example_list(), "max_upload_mb": app.config.max_upload_mb,
                                    "extensions": sorted(VIDEO_SUFFIXES | IMAGE_SUFFIXES)})
        if path == "/api/about":
            return self._json(200, app.about())
        parts = path.strip("/").split("/")
        if len(parts) == 4 and parts[:2] == ["api", "examples"] and parts[3] == "thumbnail":
            image = app.thumbnail(parts[2])
            if image is None:
                return self._error(404, "Örnek video bulunamadı.")
            self._head(200, "image/jpeg", len(image))
            self.wfile.write(image)
            return None
        if len(parts) == 3 and parts[:2] == ["api", "jobs"] and parts[2] in app.jobs:
            return self._json(200, app.jobs[parts[2]].state(parts[2]))
        if len(parts) == 2 and parts[0] == "media":
            job = app.jobs.get(parts[1])
            if job is not None and job.media is not None:
                return self._file(job.media, MEDIA_TYPES.get(job.media.suffix.lower(), "application/octet-stream"))
        if len(parts) == 3 and parts[0] == "results" and RESULT_FILE.fullmatch(parts[2]):
            job = app.jobs.get(parts[1])
            if job is not None:
                return self._file(job.folder / parts[2], "image/png" if parts[2].endswith(".png") else "image/jpeg")
        return self._error(404, "Sayfa bulunamadı.")

    def do_POST(self) -> None:
        try:
            self._post()
        except (ConnectionError, TimeoutError):
            pass

    def _post(self) -> None:
        if not self._local():
            return self._error(403, "Bu sayfa yalnızca bu bilgisayardan açılabilir.")
        url = urlsplit(self.path)
        parts = url.path.strip("/").split("/")
        if len(parts) == 4 and parts[:2] == ["api", "examples"] and parts[3] == "analyze":
            return self._analyze_example(parts[2])
        if url.path == "/api/upload":
            return self._upload(parse_qs(url.query).get("name", [""])[0])
        return self._error(404, "Sayfa bulunamadı.")

    def _analyze_example(self, example_id: str) -> None:
        app = self.server.app
        example = app.examples.get(example_id)
        video = None if example is None else app.video_of(example)
        if example is None or video is None:
            return self._error(404, "Örnek video bulunamadı.")
        if not app.busy.acquire(blocking=False):
            return self._error(409, "Başka bir analiz sürüyor; bitmesini bekleyin.")
        try:
            job_id, job = app.new_job()
            job.media = video
            job.truth = {"label": "fake" if example.label else "real", "video_id": example.video_id,
                         "manipulation": example.manipulation if example.label else None,
                         "dataset": example.dataset, "compression": example.compression}
            name = next(e["name"] for e in app.example_list() if e["id"] == example_id)
            app.start(job, video, name, convert=False, mask_video=example_mask(example, app.paths))
        except Exception:
            app.busy.release()
            raise
        return self._json(202, {"job": job_id})

    def _refuse(self, status: int, message: str, length: int) -> None:
        """Read a moderately sized body first, or the browser sees a broken connection instead of the message."""
        if length <= 2 * self.server.app.config.max_upload_mb << 20:
            while length > 0:
                chunk = self.rfile.read(min(length, 1 << 20))
                if not chunk:
                    break
                length -= len(chunk)
        self._error(status, message)

    def _upload(self, name: str) -> None:
        app = self.server.app
        length_header = self.headers.get("Content-Length", "")
        if not length_header.isdigit() or int(length_header) == 0:
            return self._error(411, "Dosya boş ya da boyutu bildirilmedi.")
        length = int(length_header)
        name = name.replace("\\", "/").rsplit("/", 1)[-1][:120]
        suffix = Path(name).suffix.lower()
        if suffix not in VIDEO_SUFFIXES | IMAGE_SUFFIXES:
            return self._refuse(415, "Desteklenmeyen dosya türü. Video ya da görüntü seçin.", length)
        if length > app.config.max_upload_mb << 20:
            return self._refuse(413, f"Dosya çok büyük (sınır {app.config.max_upload_mb} MB).", length)
        if not app.busy.acquire(blocking=False):
            return self._refuse(409, "Başka bir analiz sürüyor; bitmesini bekleyin.", length)
        job_id = None
        started = False
        try:
            job_id, job = app.new_job()
            source = job.folder / f"input{suffix}"  # the client's name never becomes a path
            with source.open("wb") as handle:
                left = length
                while left > 0:
                    chunk = self.rfile.read(min(left, 1 << 20))
                    if not chunk:
                        break
                    handle.write(chunk)
                    left -= len(chunk)
            if left:
                return self._error(400, "Dosya eksik alındı.")
            app.start(job, source, name, convert=True)
            started = True
        finally:
            if not started:
                if job_id is not None:
                    app.discard(job_id)
                app.busy.release()
        return self._json(202, {"job": job_id})


def _default_host() -> str:
    """Inside the container the published port needs all interfaces; run.ps1 publishes it on 127.0.0.1 only."""
    in_container = Path("/run/.containerenv").exists() or Path("/.dockerenv").exists()
    return "0.0.0.0" if in_container else "127.0.0.1"


def _interrupt(signum: int, frame: Any) -> None:
    raise KeyboardInterrupt


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="phdnet demo", description=__doc__)
    parser.add_argument("--port", type=int, default=8000, help="must equal the -Port of run.ps1")
    parser.add_argument("--host", default=None, help="default: 0.0.0.0 in the container, else 127.0.0.1")
    parser.add_argument("--config", default=DEFAULT_CONFIG)
    parser.add_argument("--calibration", default=None, help="calibration.json of the checkpoint")
    parser.add_argument("overrides", nargs="*", help="a.b.c=value, e.g. device=cpu")
    args = parser.parse_intermixed_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    paths = ProjectPaths.from_env()
    overrides = list(args.overrides)
    if args.calibration:
        overrides.append(f"calibration={args.calibration}")
    signal.signal(signal.SIGTERM, _interrupt)
    signal.signal(signal.SIGINT, _interrupt)
    try:
        config = load_demo_config(args.config, overrides, paths)
        examples = load_examples(config, paths)
        print("Model yükleniyor...", flush=True)
        analyzer = Analyzer.from_config(config, paths)
        analyzer.warm_up()
    except KeyboardInterrupt:
        return 0
    except (ConfigError, FileNotFoundError, ValueError) as exc:
        sys.stderr.write(f"demo: {exc}\n")
        return 1
    with tempfile.TemporaryDirectory(prefix="phdnet-demo-") as work:
        app = DemoApp(analyzer, config, examples, paths, Path(work))
        try:
            server = DemoServer((args.host or _default_host(), args.port), app)
        except OSError as exc:
            sys.stderr.write(f"demo: {args.port} numaralı kapı açılamadı: {exc}\n")
            return 1
        print(f"Demo hazır: http://127.0.0.1:{args.port}  (durdurmak için Ctrl+C)", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            print("Demo kapatılıyor.", flush=True)
        finally:
            server.server_close()
            app.busy.acquire(timeout=30)  # let a running analysis finish before its folder goes
    return 0


if __name__ == "__main__":
    sys.exit(main())
