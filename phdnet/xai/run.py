"""``phdnet xai``: run the configured analyses on a seeded FF++ selection.

Writes ``xai.json`` (per sample, per group, model level), ``readout.json``, ``panels/``,
``config.resolved.yaml`` and ``run_meta.json``.
"""

from __future__ import annotations

import argparse
import logging
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import Field, model_validator

from phdnet.config import ConfigError, StrictModel, load_config, save_resolved, validate_config
from phdnet.data.catalog import Catalog
from phdnet.data.dataset import DatasetConfig, FrameDataset
from phdnet.eval.jsonio import write_json
from phdnet.eval.scorer import resolve_device, resolve_path
from phdnet.models.checkpoint import load_checkpoint
from phdnet.paths import ProjectPaths

# Importing a module registers its analyses.
from phdnet.xai import agreement, alignment, anatomy, faithfulness, frequency, readout, sanity, stability  # noqa: F401
from phdnet.xai.cam import CAMS, SIZE
from phdnet.xai.context import (
    Analysis,
    ModelAnalysis,
    ModelParts,
    Predictor,
    SampleAnalysis,
    SampleContext,
    SampleInfo,
    parse_analysis,
)
from phdnet.xai.panels import PanelConfig, render_panel
from phdnet.xai.sampling import GROUPS, select_frames
from phdnet.xai.values import aggregate, to_json
from phdnet.utils.gitinfo import git_info
from phdnet.utils.hashing import sha256_file

LOG = logging.getLogger(__name__)
RESULT_FILE = "xai.json"
DEFAULT_CONFIG = Path(__file__).resolve().parents[2] / "configs" / "xai" / "default.yaml"


class XaiConfig(StrictModel):
    checkpoint: str
    output: str
    catalog: str = "ffpp_c23"
    catalog_file: str = "configs/data/catalog.yaml"
    groups: tuple[str, ...] = GROUPS
    per_group: int = Field(32, gt=0)
    seed: int = 42
    device: str = "cuda"
    # ~0.1 GB per image inside the phase map; results depend on it only through float rounding.
    batch_size: int = Field(16, gt=0)
    cams: tuple[str, ...] = ("layercam", "gradcam", "gradcampp")
    primary_cam: str = "layercam"
    analyses: tuple[dict[str, Any], ...] = Field(min_length=1)
    panels: PanelConfig = PanelConfig()
    overwrite: bool = False

    @model_validator(mode="after")
    def _known_names(self):
        unknown = [name for name in self.cams if name not in CAMS]
        if unknown:
            raise ValueError(f"unknown CAM method(s) {unknown}; available: {', '.join(CAMS.names())}")
        if self.primary_cam not in self.cams:
            raise ValueError(f"primary_cam {self.primary_cam!r} is not in cams {list(self.cams)}")
        if len(set(self.groups)) != len(self.groups):
            raise ValueError("groups must not repeat")
        kinds = [parse_analysis(data).kind for data in self.analyses]
        if len(set(kinds)) != len(kinds):
            raise ValueError(f"every analysis kind may appear once, got {kinds}")
        return self


def _contexts(config: XaiConfig, predictor: Predictor, paths: ProjectPaths) -> list[SampleContext]:
    catalog = Catalog.from_yaml(resolve_path(config.catalog_file, paths), paths)
    chosen = select_frames(catalog.records(config.catalog), config.groups, config.per_group, config.seed)
    dataset = FrameDataset([record for _, record in chosen], paths, DatasetConfig(target_size=SIZE, mode="eval", sbi_mode="none"))
    out = []
    for index, (group, record) in enumerate(chosen):
        sample = dataset[index]
        info = SampleInfo(index, group, record.label, record.video_id, record.frame_index, f"{record.face_root}:{record.face_path}")
        out.append(SampleContext(predictor, sample["rgb"][None], sample["mask"][0].numpy(), info, config.cams, config.primary_cam))
    return out


def _manifest_hashes(config: XaiConfig, paths: ProjectPaths) -> dict[str, str]:
    catalog = Catalog.from_yaml(resolve_path(config.catalog_file, paths), paths)
    return {part.manifest: sha256_file(paths.manifests / f"{part.manifest}.json") for part in catalog.entry(config.catalog).parts}


def run(config: XaiConfig, paths: ProjectPaths) -> Path:
    output = resolve_path(config.output, paths)
    if (output / RESULT_FILE).exists() and not config.overwrite:
        raise ConfigError(f"{output / RESULT_FILE} exists; use another output or overwrite=true")
    checkpoint = resolve_path(config.checkpoint, paths)
    loaded = load_checkpoint(checkpoint)
    predictor = Predictor(loaded.model, ModelParts.from_config(loaded.config), resolve_device(config.device), config.batch_size)

    analyses: dict[str, Analysis] = {a.kind: a for a in map(parse_analysis, config.analyses)}
    absent = {kind: reason for kind, a in analyses.items() if (reason := a.unavailable(predictor.parts))}
    active = {kind: a for kind, a in analyses.items() if kind not in absent}
    contexts = _contexts(config, predictor, paths)
    save_resolved(config, output)

    samples: list[dict[str, Any]] = []
    panels_done: dict[str, int] = {}
    started = time.perf_counter()
    for context in contexts:
        began = time.perf_counter()
        results = {kind: a(context) for kind, a in active.items() if isinstance(a, SampleAnalysis)}
        plain, reasons = to_json(results)
        info = context.info
        samples.append({**info.__dict__, "prob": context.clean.prob, "results": plain, "undefined": reasons})
        if panels_done.get(info.group, 0) < config.panels.per_group:
            panels_done[info.group] = panels_done.get(info.group, 0) + 1
            render_panel(context, config.panels, output / "panels" / f"{info.index:04d}_{info.group}.png")
        LOG.info("sample %d/%d (%s): %.1f s", info.index + 1, len(contexts), info.group, time.perf_counter() - began)
    seconds = time.perf_counter() - started

    model_results: dict[str, Any] = {}
    model_reasons: dict[str, str] = {}
    for kind, analysis in active.items():
        if not isinstance(analysis, ModelAnalysis):
            continue
        plain, reasons = to_json(analysis.run(predictor, contexts))
        model_results[kind] = plain
        model_reasons.update({f"{kind}.{key}": value for key, value in reasons.items()})
        if analysis.output_file:
            write_json(output / analysis.output_file, {"values": plain, "undefined": reasons})

    meta = {
        "checkpoint": {"path": str(checkpoint), "sha256": sha256_file(checkpoint)},
        "model_config": loaded.config.model_dump(mode="json"),
        "manifests_sha256": _manifest_hashes(config, paths),
        "config": config.model_dump(mode="json"),
        **git_info(paths.project),
        "num_samples": len(contexts),
        "seconds_per_sample": seconds / len(contexts),
    }
    write_json(
        output / RESULT_FILE,
        {
            "meta": meta,
            "absent": absent,
            "samples": samples,
            "groups": aggregate([(s["group"], s["label"], s["results"]) for s in samples], config.groups),
            "model": model_results,
            "model_undefined": model_reasons,
        },
    )
    return output


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="phdnet xai", description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    parser.add_argument("overrides", nargs="*", help="a.b.c=value, e.g. checkpoint=... output=...")
    args = parser.parse_intermixed_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    try:
        config = validate_config(XaiConfig, load_config(args.config, args.overrides))
        output = run(config, ProjectPaths.from_env())
    except (ConfigError, FileNotFoundError, ValueError) as exc:
        sys.stderr.write(f"xai: {exc}\n")
        return 1
    sys.stdout.write(f"{output / RESULT_FILE}\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
