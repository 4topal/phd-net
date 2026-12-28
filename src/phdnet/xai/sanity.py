"""Adebayo cascading randomisation: a CAM that survives random weights does not explain the model."""

from __future__ import annotations

import copy
from collections.abc import Sequence
from typing import Any, Literal

import torch
import torch.nn as nn
from pydantic import Field

from phdnet.eval.predict import evenly_spaced_indices
from phdnet.xai.agreement import pearson, spearman, ssim
from phdnet.xai.cam import explain
from phdnet.xai.context import ANALYSES, ModelAnalysis, Predictor, SampleContext
from phdnet.xai.values import summarise, to_json

# Randomised from the output towards the input, each stage on top of the previous ones.
STAGES = ("classifier", "shared_neck", "dfsc_14")
_METRICS = {"pearson": pearson, "spearman": spearman, "ssim": ssim}


# Parameters that belong to no standard layer, with the value the model gives them at construction.
# The reference filled the gammas with Kaiming noise, which turns near-zero gates into large ones: that is not
# an untrained block but a broken one. Intentional difference.
_INITIAL_VALUES = {"gamma_s": 0.0, "gamma_f": 0.0}


def reset_weights(module: nn.Module) -> None:
    """Back to an untrained state, layer by layer."""
    for sub in module.modules():
        if hasattr(sub, "reset_parameters"):
            sub.reset_parameters()
            continue
        for name, parameter in sub.named_parameters(recurse=False):
            if name not in _INITIAL_VALUES:
                raise ValueError(f"no initial value known for parameter {name!r} of {type(sub).__name__}")
            with torch.no_grad():
                parameter.fill_(_INITIAL_VALUES[name])


def cascading_randomisation(
    predictor: Predictor, contexts: Sequence[SampleContext], seed: int = 1234
) -> tuple[list[str], list[list[dict[str, Any]]]]:
    """Per stage and per sample: similarity of the primary CAM to the one of the trained model."""
    model = copy.deepcopy(predictor.model)
    names: list[str] = []
    rows: list[list[dict[str, Any]]] = []
    done: list[str] = []
    originals = [context.cam for context in contexts]  # computed before anything is randomised
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(seed)
        for stage in STAGES:
            module = getattr(model, stage, None)
            if module is None:
                continue
            reset_weights(module)
            model.eval()
            done.append(stage)
            randomised = predictor.replace_model(model)
            stage_rows = []
            for context, original in zip(contexts, originals):
                result = explain(randomised, context.rgb, (context.primary_cam,), phase_map=context.phase_map)
                cam = result.cams[context.primary_cam]
                stage_rows.append({key: metric(original, cam) for key, metric in _METRICS.items()})
            names.append("+".join(done))
            rows.append(stage_rows)
    return names, rows


@ANALYSES.register("sanity")
class Sanity(ModelAnalysis):
    """Uses ``n_samples`` images spread evenly over the selection, so every group takes part."""

    kind: Literal["sanity"] = "sanity"
    n_samples: int = Field(16, ge=1)
    seed: int = 1234

    def run(self, predictor: Predictor, contexts: Sequence[SampleContext]) -> dict[str, Any]:
        chosen = [contexts[i] for i in evenly_spaced_indices(len(contexts), self.n_samples)]
        names, rows = cascading_randomisation(predictor, chosen, self.seed)
        groups = list(dict.fromkeys(context.info.group for context in chosen))
        stages = {}
        for name, stage_rows in zip(names, rows):
            plain = [to_json(row)[0] for row in stage_rows]
            stages[name] = {
                "all": {key: summarise([row[key] for row in plain]) for key in _METRICS},
                "groups": {
                    group: {
                        key: summarise([row[key] for row, c in zip(plain, chosen) if c.info.group == group])
                        for key in _METRICS
                    }
                    for group in groups
                },
            }
        return {"n_samples": len(chosen), "sample_indices": [c.info.index for c in chosen], "stages": stages}
