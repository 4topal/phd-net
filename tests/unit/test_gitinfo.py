from __future__ import annotations

import subprocess

from phdnet.utils import gitinfo
from phdnet.utils.hashing import tree_sha256


def _fake_repo(tmp_path, head, refs=None, packed=None):
    git = tmp_path / ".git"
    git.mkdir()
    (git / "HEAD").write_text(head, encoding="utf-8")
    for ref, sha in (refs or {}).items():
        path = git / ref
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(sha + "\n", encoding="utf-8")
    if packed:
        (git / "packed-refs").write_text(packed, encoding="utf-8")
    return tmp_path


def test_dot_git_loose_ref(tmp_path, monkeypatch):
    monkeypatch.setattr(gitinfo.shutil, "which", lambda _: None)
    root = _fake_repo(tmp_path, "ref: refs/heads/main\n", {"refs/heads/main": "a" * 40})
    info = gitinfo.git_info(root)
    assert info["git_commit"] == "a" * 40 and info["git_source"] == ".git"
    assert info["git_dirty"] is None and "dirty state unknown" in info["git_error"]


def test_dot_git_packed_ref(tmp_path, monkeypatch):
    monkeypatch.setattr(gitinfo.shutil, "which", lambda _: None)
    root = _fake_repo(tmp_path, "ref: refs/heads/x\n", packed="# pack\n" + "b" * 40 + " refs/heads/x\n")
    assert gitinfo.git_info(root)["git_commit"] == "b" * 40


def test_dot_git_detached(tmp_path, monkeypatch):
    monkeypatch.setattr(gitinfo.shutil, "which", lambda _: None)
    root = _fake_repo(tmp_path, "c" * 40 + "\n")
    assert gitinfo.git_info(root)["git_commit"] == "c" * 40


def test_no_repo(tmp_path, monkeypatch):
    monkeypatch.setattr(gitinfo.shutil, "which", lambda _: None)
    info = gitinfo.git_info(tmp_path)
    assert info["git_commit"] is None and info["git_source"] is None and info["git_error"]


def test_binary_failure_falls_back(tmp_path, monkeypatch):
    monkeypatch.setattr(gitinfo.shutil, "which", lambda _: "/usr/bin/git")

    def boom(*_a, **_k):
        raise subprocess.CalledProcessError(128, "git", stderr="dubious ownership")

    monkeypatch.setattr(gitinfo.subprocess, "run", boom)
    root = _fake_repo(tmp_path, "d" * 40)
    info = gitinfo.git_info(root)
    assert info["git_commit"] == "d" * 40 and "dubious ownership" in info["git_error"]


def test_tree_sha256_order_and_content(tmp_path):
    (tmp_path / "a.py").write_text("x", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.py").write_text("y", encoding="utf-8")
    first = tree_sha256(tmp_path)
    assert first == tree_sha256(tmp_path)
    (tmp_path / "sub" / "b.py").write_text("z", encoding="utf-8")
    assert tree_sha256(tmp_path) != first
