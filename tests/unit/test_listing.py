from __future__ import annotations

import os

import pytest

from phdnet.utils.listing import list_folders, walk_tree


@pytest.fixture
def tree(tmp_path):
    for rel in ("a/x/1.png", "a/x/2.png", "a/y/3.png", "b/CDF/4.png", "b/z/5.png", "top.txt"):
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text("", encoding="utf-8")
    (tmp_path / "empty").mkdir()
    return str(tmp_path)


def test_walk_equals_os_walk(tree):
    assert list(walk_tree(tree)) == list(os.walk(tree))


def test_walk_skip_and_pruning(tree):
    def pruned(walk):
        out = []
        for directory, dirs, files in walk:
            dirs[:] = [d for d in dirs if d.lower() not in {"cdf", "a"}]
            out.append((directory, list(dirs), files))
        return out

    assert pruned(walk_tree(tree)) == pruned(os.walk(tree))
    skipped = [d for d, _, _ in walk_tree(tree, skip={"cdf"})]
    assert skipped == [d for d, _, _ in os.walk(tree) if not d.lower().endswith("cdf")]


def test_walk_does_not_follow_links(tree):
    try:
        os.symlink(os.path.join(tree, "a"), os.path.join(tree, "b", "link"), target_is_directory=True)
    except OSError:
        pytest.skip("symlinks not permitted")
    assert list(walk_tree(tree)) == list(os.walk(tree))


def test_missing_top_and_list_folders(tree):
    assert list(walk_tree(os.path.join(tree, "nope"))) == []
    x, nope, file = (os.path.join(tree, p) for p in ("a/x", "nope", "top.txt"))
    assert list_folders([x, nope, x, file]) == {x: frozenset({"1.png", "2.png"}), nope: None, file: None}
