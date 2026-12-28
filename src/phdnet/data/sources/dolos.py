"""DOLOS (WACV) inpainting benchmark on CelebA-HQ: reals + lama/ldm/pluralistic/repaint test images."""

from __future__ import annotations

import os
from typing import Any

from phdnet.data.schema import FrameRecord
from phdnet.data.sources.base import (
    SOURCES,
    SourceConverter,
    SourceError,
    SourceParams,
    build_header,
    is_image,
    list_images,
    rel_to_root,
)
from phdnet.paths import ProjectPaths
from phdnet.utils.listing import walk_tree


class DolosParams(SourceParams):
    methods: tuple[str, ...] | None = ("lama", "ldm", "pluralistic", "repaint-p2-9k")  # None: every folder
    require_masks: bool = True  # an unmasked fake is an error: it would silently leave the pixel metrics


def build_mask_index(mask_dirs: list[str]) -> dict[str, str]:
    """Mask stem -> path; the first directory (and first file in sorted order) wins."""
    index: dict[str, str] = {}
    for mask_dir in mask_dirs:
        if not mask_dir or not os.path.isdir(mask_dir):
            continue
        for dirpath, _dirnames, filenames in walk_tree(mask_dir):
            for name in sorted(filenames):
                if is_image(name):
                    stem = os.path.splitext(name)[0]
                    if stem not in index:
                        index[stem] = os.path.normpath(os.path.join(dirpath, name))
    return index


@SOURCES.register("dolos")
class DolosSource(SourceConverter):
    """Masks are looked up by image stem, first in the method's own ``masks/test`` folder. Their polarity is
    inverted (black = inpainted), so every record sets ``invert_mask_polarity``.

    The reference only looked in shared ``masks`` folders, which the dataset does not have: it never found a mask.
    Intentional difference."""

    name = "dolos"
    params_model = DolosParams

    @classmethod
    def unavailable_reason(cls, paths: ProjectPaths) -> str | None:
        return None if paths.dolos.is_dir() else f"DOLOS root not found: {paths.dolos}"

    def convert(self, paths: ProjectPaths) -> tuple[list[FrameRecord], dict[str, Any]]:
        params: DolosParams = self.params  # type: ignore[assignment]
        root = str(paths.dolos)
        if not os.path.isdir(root):
            raise SourceError(f"DOLOS root not found: {root}")
        celebahq = os.path.join(root, "celebahq")
        real_dir = next((p for p in (os.path.join(celebahq, "real", "test"), os.path.join(root, "real", "test")) if os.path.isdir(p)), None)
        fake_base = next((p for p in (os.path.join(celebahq, "fake"), os.path.join(root, "fake")) if os.path.isdir(p)), None)
        shared_masks = build_mask_index([
            os.path.join(root, "masks", "test"),
            os.path.join(celebahq, "masks", "test"),
            os.path.join(celebahq, "masks"),
            os.path.join(root, "masks"),
        ])
        if params.methods is None:
            methods = sorted(n for n in os.listdir(fake_base) if os.path.isdir(os.path.join(fake_base, n))) if fake_base else []
        else:
            methods = list(params.methods)
        records: list[FrameRecord] = []
        seen: set[tuple[str, int, str]] = set()
        methods_found: list[str] = []

        def add(image: str, index: int, label: int, manipulation: str, mask_index: dict[str, str]) -> None:
            stem = os.path.splitext(os.path.basename(image))[0]
            mask = mask_index.get(stem)
            face_path = rel_to_root(image, paths.dolos)
            key = (face_path, label, manipulation)
            if key in seen:  # The reference dedupes on (file, label, manipulation)
                return
            seen.add(key)
            records.append(
                FrameRecord(
                    dataset="dolos",
                    label=label,
                    manipulation=manipulation,
                    compression="raw",
                    video_id=stem,
                    frame_index=index,
                    face_idx=0,
                    face_root="dolos",
                    face_path=face_path,
                    split="test",
                    mask_root="dolos" if mask else None,
                    mask_path=rel_to_root(mask, paths.dolos) if mask else None,
                    invert_mask_polarity=True,
                )
            )

        if real_dir:
            for index, image in enumerate(list_images(real_dir)):
                add(image, index, 0, "real", shared_masks)
        if fake_base:
            for method in methods:
                method_dir = os.path.join(fake_base, method)
                if not os.path.isdir(method_dir):
                    continue
                images_dir = os.path.join(method_dir, "images", "test")
                if not os.path.isdir(images_dir):
                    alt = os.path.join(method_dir, "test")
                    if os.path.isdir(alt):
                        images_dir = alt
                images = list_images(images_dir)
                if not images:
                    continue
                methods_found.append(method)
                # Different methods share image names, so one common index would mix up their masks.
                masks = {**shared_masks, **build_mask_index([os.path.join(method_dir, "masks", "test")])}
                for index, image in enumerate(images):
                    add(image, index, 1, method, masks)
        if not records:
            raise SourceError(f"no DOLOS images found under {root}")
        unmasked = [r.face_path for r in records if r.label == 1 and r.mask_path is None]
        if unmasked and params.require_masks:
            raise SourceError(f"{len(unmasked)} DOLOS fakes have no mask, e.g. {unmasked[0]}")
        missing_methods = [m for m in methods if m not in methods_found]
        header = build_header(self.name, self.manifest_name, params, [], records, methods_found=methods_found, methods_missing=missing_methods)
        return records, header
