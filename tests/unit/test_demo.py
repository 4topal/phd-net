"""Demo: decision logic, mask back-projection and the local server, with a fake detector and scorer."""

from __future__ import annotations

import http.client
import json
import shutil
import threading
import time
from pathlib import Path

import cv2
import numpy as np
import pytest

from phdnet.demo.analyze import AnalysisError, Analyzer, Thresholds, load_thresholds, project_mask
from phdnet.demo.config import DemoConfig, Example, ExampleList, example_video, load_demo_config, load_examples
from phdnet.demo.playback import playable_video
from phdnet.demo.server import DemoApp, DemoServer
from phdnet.eval.scorer import ScoreBatch
from phdnet.extract.align import ARCFACE_DST_112, align_crop
from phdnet.extract.config import ExtractConfig
from phdnet.extract.detect import FaceDetection
from phdnet.paths import ProjectPaths

KPS = (ARCFACE_DST_112 + np.array([80.0, 60.0])).astype(np.float32)


class FakeDetector:
    """A face wherever the frame is not black."""

    def detect(self, frame_bgr):
        return [FaceDetection((80.0, 60.0, 112.0, 112.0), 0.9, KPS)] if frame_bgr.any() else []


class FakeScorer:
    def __init__(self, logit: float) -> None:
        self.logit = logit

    def score(self, rgb, with_mask):
        mask = np.zeros((len(rgb), 224, 224), dtype=np.float32)
        mask[:, 60:160, 60:160] = 1.0
        return ScoreBatch(logit=np.full(len(rgb), self.logit, dtype=np.float32), mask_prob=mask)


def _analyzer(logit: float, config: DemoConfig = DemoConfig()) -> Analyzer:
    return Analyzer(FakeDetector(), FakeScorer(logit), Thresholds(video=0.57, frame=0.40), ExtractConfig(), config)


def _png(path: Path, value: int = 128) -> Path:
    cv2.imwrite(str(path), np.full((240, 320, 3), value, dtype=np.uint8))
    return path


def _video(path: Path, values: list[int]) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10.0, (320, 240))
    for value in values:
        writer.write(np.full((240, 320, 3), value, dtype=np.uint8))
    writer.release()
    return path


# logit 0 -> probability 0.5: above the frame threshold, below the video threshold
@pytest.mark.parametrize("name, decision, threshold", [("a.png", "fake", 0.40), ("a.avi", "real", 0.57)])
def test_images_and_videos_use_their_own_threshold(tmp_path, name, decision, threshold):
    source = tmp_path / name
    _png(source) if name.endswith("png") else _video(source, [128] * 4)
    result = _analyzer(0.0).analyze(source, tmp_path / "out")
    assert (result["score"], result["decision"], result["threshold"]) == (0.5, decision, threshold)


def test_mask_only_for_a_fake_decision(tmp_path):
    source = _video(tmp_path / "a.avi", [128] * 4)
    fake = _analyzer(5.0).analyze(source, tmp_path / "fake")
    real = _analyzer(-5.0).analyze(source, tmp_path / "real")
    assert all(f["mask"] and (tmp_path / "fake" / f["overlay"]).is_file() for f in fake["frames"])
    assert all(f["mask"] is None for f in real["frames"])
    assert not list((tmp_path / "real").glob("mask_*"))


def test_the_true_mask_is_shown_but_does_not_change_the_result(tmp_path):
    source = _video(tmp_path / "a.avi", [128] * 4)
    masks = _video(tmp_path / "mask.avi", [255] * 4)
    plain = _analyzer(-5.0).analyze(source, tmp_path / "plain")
    shown = _analyzer(-5.0).analyze(source, tmp_path / "shown", mask_video=masks)
    assert (plain["score"], plain["decision"]) == (shown["score"], shown["decision"])
    assert all(f["face_truth"] is None and f["face"] for f in plain["frames"])
    layer = cv2.imread(str(tmp_path / "shown" / shown["frames"][0]["face_truth"]), cv2.IMREAD_UNCHANGED)
    assert layer.shape == (256, 256, 4) and layer[128, 128, 3] > 0


def test_frames_without_a_face_do_not_count(tmp_path):
    result = _analyzer(5.0).analyze(_video(tmp_path / "a.avi", [128, 0, 128, 0]), tmp_path / "out")
    assert (result["frames_sampled"], result["frames_with_face"]) == (4, 2)
    assert [f["score"] is None for f in result["frames"]] == [False, True, False, True]


def test_no_face_at_all_gives_no_decision(tmp_path):
    result = _analyzer(5.0).analyze(_video(tmp_path / "a.avi", [0] * 3), tmp_path / "out")
    assert result["decision"] is None and result["score"] is None and "yüz bulunamadı" in result["message"]


@pytest.mark.parametrize("name", ["broken.mp4", "broken.png", "notes.txt"])
def test_unreadable_files_raise_a_user_message(tmp_path, name):
    (tmp_path / name).write_text("not media")
    with pytest.raises(AnalysisError):
        _analyzer(0.0).analyze(tmp_path / name, tmp_path / "out")


def test_mask_goes_back_to_the_place_of_the_crop():
    frame = np.zeros((480, 640, 3), dtype=np.uint8)
    points = ARCFACE_DST_112 * 2.0 + np.array([300.0, 120.0])
    truth = np.zeros((480, 640), dtype=np.uint8)
    truth[200:280, 380:460] = 255
    _, crop_mask, affine = align_crop(frame, points, mask=truth)
    model_mask = cv2.resize(crop_mask, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    back = project_mask(model_mask, affine, 256, (480, 640)) >= 0.5
    expected = truth > 0
    assert (back & expected).sum() / (back | expected).sum() > 0.95


def test_thresholds_must_belong_to_the_checkpoint(tmp_path):
    entry = {"thresholds": {"youden": 0.57}}
    path = tmp_path / "calibration.json"
    path.write_text(json.dumps({"format_version": 1, "checkpoint_sha256": "a", "frame": entry, "video": {"mean": entry}}))
    assert load_thresholds(path, "a") == Thresholds(0.57, 0.57)
    with pytest.raises(ValueError):
        load_thresholds(path, "b")
    with pytest.raises(FileNotFoundError):
        load_thresholds(tmp_path / "missing.json", "a")


def test_shipped_configs_load():
    paths = ProjectPaths.from_env()
    config = load_demo_config("configs/demo/demo.yaml", [], paths)
    examples = load_examples(config, paths).examples
    typical = [e for e in examples if e.group == "ffpp"]
    assert [e.label for e in typical].count(0) == 2
    assert {e.manipulation for e in typical} == {"youtube", "Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures"}
    assert {(e.dataset, e.compression) for e in examples} >= {("ffpp", "c40"), ("celebdf", "c23")}
    assert sum(e.failure for e in examples) == 1


# --- server ----------------------------------------------------------------------------------------


@pytest.fixture
def served(tmp_path):
    ffpp = tmp_path / "ffpp"
    videos = ffpp / "original_sequences" / "youtube" / "c23" / "videos"
    videos.mkdir(parents=True)
    _video(videos / "001.mp4", [128] * 3)
    paths = ProjectPaths(**{name: tmp_path for name in ProjectPaths.__dataclass_fields__ if name != "ffpp"}, ffpp=ffpp)
    examples = ExampleList(examples=(
        Example(id="here", manipulation="youtube", video_id="001"),
        Example(id="gone", manipulation="Deepfakes", video_id="002_003"),
    ))
    config = DemoConfig(max_upload_mb=1)
    app = DemoApp(_analyzer(-5.0, config), config, examples, paths, tmp_path / "work")
    server = DemoServer(("127.0.0.1", 0), app)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield app, server.server_address[1]
    server.shutdown()
    server.server_close()
    thread.join()


def _request(port, method, path, body=None, headers=None):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=20)
    connection.request(method, path, body=body, headers=headers or {})
    response = connection.getresponse()
    data = response.read()
    connection.close()
    return response.status, data


def _finished(port, job):
    for _ in range(200):
        state = json.loads(_request(port, "GET", f"/api/jobs/{job}")[1])
        if state["status"] != "running":
            return state
        time.sleep(0.05)
    raise AssertionError("job did not finish")


def test_page_and_example_list_hide_the_label(served):
    _, port = served
    assert _request(port, "GET", "/")[0] == 200
    assert _request(port, "GET", "/static/app.js")[0] == 200
    listed = json.loads(_request(port, "GET", "/api/examples")[1])["examples"]
    assert [item["available"] for item in listed] == [True, False]
    assert not any(key in item for item in listed for key in ("label", "manipulation", "video_id"))


def test_thumbnails_and_results(served):
    _, port = served
    status, data = _request(port, "GET", "/api/examples/here/thumbnail")
    assert status == 200 and cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR).shape[1] == 320
    assert _request(port, "GET", "/api/examples/gone/thumbnail")[0] == 404
    assert json.loads(_request(port, "GET", "/api/about")[1]) == {"results": {}, "parameters": None}


def test_example_analysis(served):
    _, port = served
    status, data = _request(port, "POST", "/api/examples/here/analyze")
    assert status == 202
    job = json.loads(data)["job"]
    state = _finished(port, job)
    assert state["result"]["decision"] == "real" and state["truth"]["label"] == "real"
    image = state["result"]["frames"][0]["image"]
    assert _request(port, "GET", f"/results/{job}/{image}")[0] == 200
    status, data = _request(port, "GET", f"/media/{job}", headers={"Range": "bytes=0-9"})
    assert status == 206 and len(data) == 10
    assert _request(port, "POST", "/api/examples/gone/analyze")[0] == 404


@pytest.mark.parametrize("path", [
    "/static/../server.py", "/static/%2e%2e/server.py", "/../../etc/passwd", "/results/x/..%2f..%2fsecret",
    "/media/../../etc/passwd", "/api/examples/../video",
])
def test_no_path_leaves_the_served_files(served, path):
    assert _request(served[1], "GET", path)[0] == 404


def test_result_names_are_restricted(served, tmp_path):
    _, port = served
    job = json.loads(_request(port, "POST", "/api/examples/here/analyze")[1])["job"]
    _finished(port, job)
    (tmp_path / "work" / job / "secret.txt").write_text("x")
    assert _request(port, "GET", f"/results/{job}/secret.txt")[0] == 404


def test_other_hosts_and_origins_are_refused(served):
    _, port = served
    assert _request(port, "GET", "/", headers={"Host": "evil.example"})[0] == 403
    assert _request(port, "POST", "/api/examples/here/analyze", headers={"Origin": "http://evil.example"})[0] == 403


def test_upload_limits(served, tmp_path):
    app, port = served
    assert _request(port, "POST", "/api/upload?name=a.exe", body=b"x")[0] == 415
    assert _request(port, "POST", "/api/upload?name=a.png", body=b"x" * ((1 << 20) + 1))[0] == 413
    assert _request(port, "POST", "/api/upload?name=a.png", body=b"")[0] == 411
    with app.busy:
        assert _request(port, "POST", "/api/upload?name=a.png", body=b"x")[0] == 409
        assert _request(port, "POST", "/api/examples/here/analyze")[0] == 409
    assert not app.jobs


def test_upload_is_analysed_and_its_name_never_becomes_a_path(served, tmp_path):
    _, port = served
    body = _png(tmp_path / "face.png").read_bytes()
    job = json.loads(_request(port, "POST", "/api/upload?name=..%2F..%2Fface.png", body=body)[1])["job"]
    state = _finished(port, job)
    assert state["result"]["file"] == "face.png" and state["truth"] is None
    assert (tmp_path / "work" / job / "input.png").read_bytes() == body


def test_a_broken_upload_reports_an_error_and_frees_the_server(served):
    app, port = served
    job = json.loads(_request(port, "POST", "/api/upload?name=a.mp4", body=b"junk")[1])["job"]
    assert _finished(port, job)["status"] == "error"
    assert app.busy.acquire(timeout=5)
    app.busy.release()


def test_example_video_is_none_when_missing(tmp_path):
    paths = ProjectPaths(**{name: tmp_path for name in ProjectPaths.__dataclass_fields__})
    assert example_video(Example(id="a", manipulation="FaceSwap", video_id="001_002"), paths) is None


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not installed")
def test_a_video_the_browser_cannot_play_is_converted(tmp_path):
    out = playable_video(_video(tmp_path / "a.avi", [128] * 3), tmp_path / "play.mp4")
    assert out == tmp_path / "play.mp4" and out.stat().st_size > 0
    assert playable_video(out, tmp_path / "again.mp4") == out  # H.264 mp4 is served as it is
