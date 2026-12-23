"""Guard: the reference code must stay byte-identical to commit 3be0e12.

Every equivalence test and golden output compares against archive/src_v3/ and archive/src/. If either tree
changes, these hashes fail; update them only together with a new reference commit.
"""

from __future__ import annotations

from phdnet.paths import project_root
from phdnet.utils.hashing import tree_sha256

SRC_V3_TREE_SHA256 = "b1b2279f04055304cca76e3c5f439f0b5307a9c6f6530d683025a5773816de56"
SRC_TREE_SHA256 = "3ca36f3c7b5670e4950087fefea448b08fff79d4deac51708d137f0badaa7517"


def test_src_v3_untouched():
    assert tree_sha256(project_root() / "archive" / "src_v3") == SRC_V3_TREE_SHA256


def test_src_untouched():
    assert tree_sha256(project_root() / "archive" / "src") == SRC_TREE_SHA256
