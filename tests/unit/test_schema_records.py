from __future__ import annotations

from pathlib import Path

import pytest

from phdnet.data.schema import (
    FrameRecord, ManifestError, read_manifest, record_from_legacy_item, split_root, write_manifest,
)
from phdnet.paths import ProjectPaths


def _paths(tmp_path: Path) -> ProjectPaths:
    names = [f for f in ProjectPaths.__dataclass_fields__]
    kwargs = {name: tmp_path / name for name in names}
    kwargs["processed"] = tmp_path / "data" / "processed_v3"
    kwargs["project"] = tmp_path
    return ProjectPaths(**kwargs)


def _record(**kw):
    base = dict(dataset="ffpp", label=1, manipulation="Deepfakes", compression="c23", video_id="000_003",
                frame_index=5, face_idx=0, face_root="processed", face_path="ffpp/faces/a.png")
    base.update(kw)
    return FrameRecord(**base)


def test_split_root_prefers_deepest(tmp_path):
    paths = _paths(tmp_path)
    assert split_root(tmp_path / "data/processed_v3/ffpp/faces/x.png", paths) == ("processed", "ffpp/faces/x.png")
    assert split_root(tmp_path / "other.txt", paths) == ("project", "other.txt")


def test_split_root_outside(tmp_path):
    with pytest.raises(ManifestError):
        split_root(Path("/elsewhere/x.png").resolve(), _paths(tmp_path / "p"))


def test_record_validation():
    with pytest.raises(ManifestError):
        _record(label=2)
    with pytest.raises(ManifestError):
        _record(face_root="nowhere")
    with pytest.raises(ManifestError):
        _record(mask_root="processed")
    with pytest.raises(ManifestError):
        _record(face_path="C:\\x.png")


def test_video_key_and_files(tmp_path):
    paths = _paths(tmp_path)
    rec = _record(mask_root="processed", mask_path="ffpp/masks/a.png")
    assert rec.video_key == "ffpp/Deepfakes/c23/000_003"
    assert rec.face_file(paths) == paths.processed / "ffpp/faces/a.png"
    assert rec.mask_file(paths) == paths.processed / "ffpp/masks/a.png" and rec.has_mask


def test_legacy_item(tmp_path):
    paths = _paths(tmp_path)
    item = {"rgb_path": str(paths.processed / "ffpp/faces/a.png"), "mask_path": "", "label": 0,
            "manipulation": "youtube", "compression": "c23", "video_id": "000", "frame_index": 3,
            "face_idx": 0, "dataset": "ffpp", "real_group": "ffpp", "sequence": "s1"}
    rec = record_from_legacy_item(item, paths, split="test")
    assert rec.mask_path is None and rec.split == "test" and rec.real_group == "ffpp"
    assert rec.extra == {"sequence": "s1"}


def test_manifest_round_trip(tmp_path):
    recs = [_record(), _record(frame_index=6, extra={"k": 1})]
    path = write_manifest(tmp_path / "m.json", recs, {"converter": "test"})
    back, header = read_manifest(path)
    assert back == recs and header["source"] == {"converter": "test"} and header["schema_version"] == 2


def test_manifests_root_env(monkeypatch, tmp_path):
    from phdnet import paths

    monkeypatch.delenv("PHD_NET_MANIFESTS", raising=False)
    assert paths.manifests_root() == paths.project_root() / "data" / "manifests_v2"
    monkeypatch.setenv("PHD_NET_MANIFESTS", str(tmp_path))
    assert paths.manifests_root() == tmp_path.resolve()
    assert paths.ProjectPaths.from_env().manifests == tmp_path.resolve()
