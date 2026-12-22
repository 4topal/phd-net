"""phdnet models and losses must be bit-identical to src/phasefreq_net.py on CPU."""

from __future__ import annotations

import os

os.environ["HF_HUB_OFFLINE"] = "1"  # a cache miss must fail, never download

from contextlib import nullcontext

import huggingface_hub.constants
import pytest
import torch

from phdnet.losses import CompositeLoss, LossConfig
from phdnet.models import Meso4Config, build_model
from phdnet.models.checkpoint import config_from_legacy
from src.mesonet import Meso4
from src.phasefreq_net import PHDNet, PHDNetMultiTaskLoss
from src_v3.train_v3 import _Meso4Wrapper

huggingface_hub.constants.HF_HUB_OFFLINE = True

LEGACY_ARGS = {"model": "phdnet", "freq_drop_prob": 0.2, "disable_her": False, "disable_edge_guide": False}
MODES = ["full", "no_qpc", "no_lfg", "no_dfsc", "classical_freq", "no_ccm", "monochrome_pc", "baseline"]
VARIANTS = {mode: (mode, {}) for mode in MODES} | {
    "disable_her": ("full", {"disable_her": True}),
    "disable_edge_guide": ("full", {"disable_edge_guide": True}),
    "no_freqdrop": ("full", {"freq_drop_prob": 0.0}),
}
PARAMETER_COUNTS = {
    "full": 1_505_559, "no_qpc": 1_503_222, "no_lfg": 1_450_702, "no_dfsc": 1_496_500,
    "classical_freq": 1_474_510, "baseline": 1_054_289,
}
# name -> (labels, has_mask, is_sbi, masks with positive pixels); SBI, masked and unmasked fakes, reals.
MIXED = ([0, 0, 1, 1, 1, 1], [True, True, True, True, False, False], [0, 0, 0, 1, 0, 1], [2, 3])
BATCHES = {
    "mixed": MIXED,
    "no_positive_masks": (MIXED[0], MIXED[1], MIXED[2], []),
    "no_reals": ([1, 1, 1, 1], [True, True, False, False], [0, 1, 0, 0], [0, 1]),
    "no_fakes": ([0, 0, 0, 0], [True, True, True, True], [0, 0, 0, 0], []),
    "nothing_masked": ([0, 0, 1, 1], [False, False, False, False], [0, 0, 1, 0], []),
}


@pytest.fixture(scope="module", autouse=True)
def deterministic():
    previous = torch.are_deterministic_algorithms_enabled(), torch.get_num_threads()
    torch.use_deterministic_algorithms(True)
    # run_all.sh runs parts side by side; the default of one thread per core then thrashes.
    torch.set_num_threads(4)
    yield
    torch.use_deterministic_algorithms(previous[0])
    torch.set_num_threads(previous[1])


def build_pair(name: str, pretrained: bool = False, seed: int = 42):
    mode, flags = VARIANTS[name]
    config = config_from_legacy({**LEGACY_ARGS, **flags}, mode)
    if pretrained:
        config = config.model_copy(update={"backbone": config.backbone.model_copy(update={"pretrained": True})})
    torch.manual_seed(seed)
    old = PHDNet(ablation_mode=mode, use_pretrained_backbone=pretrained, **flags)
    old_rng = torch.get_rng_state()
    torch.manual_seed(seed)
    new = build_model(config)
    assert torch.equal(torch.get_rng_state(), old_rng)
    return old, new


def assert_same_tensors(old: dict, new: dict):
    assert list(old) == list(new)
    different = [key for key in old if not torch.equal(old[key], new[key])]
    assert not different, different


def assert_same_outputs(old: dict, new):
    for key in ("logits", "embedding", "mask_logits", "her_global", "fused_14", "pooled"):
        value = getattr(new, key)
        if old[key] is None:
            assert value is None, key
        else:
            assert value.dtype == old[key].dtype and torch.equal(value, old[key]), key


def images(n: int) -> torch.Tensor:
    return torch.rand(n, 3, 224, 224, generator=torch.Generator().manual_seed(1))


@pytest.mark.parametrize("name", VARIANTS)
def test_seeded_initialisation(name):
    old, new = build_pair(name)
    assert_same_tensors(old.state_dict(), new.state_dict())
    assert_same_tensors(dict(old.named_buffers()), dict(new.named_buffers()))
    assert [n for n, _ in old.named_parameters()] == [n for n, _ in new.named_parameters()]
    count = sum(p.numel() for p in new.parameters())
    assert count == sum(p.numel() for p in old.parameters())
    if name in PARAMETER_COUNTS:
        assert count == PARAMETER_COUNTS[name]


@pytest.mark.parametrize("name", VARIANTS)
def test_eval_forward(name):
    old, new = build_pair(name)
    old.eval(), new.eval()
    x = images(3)
    with torch.no_grad():
        for compute_mask in (True, False):
            assert_same_outputs(old(x, compute_mask=compute_mask), new(x, compute_mask=compute_mask))


def train_step(name, batch="mixed", loc_only=False, freeze=True, autocast=False, **loss_kwargs):
    labels_list, has_list, sbi_list, positive = BATCHES[batch]
    labels = torch.tensor(labels_list, dtype=torch.float32)
    has_mask = torch.tensor(has_list)
    is_sbi = torch.tensor(sbi_list, dtype=torch.bool)
    masks = torch.zeros(len(labels_list), 1, 224, 224)
    for index in positive:
        masks[index, :, 60:150, 50:160] = 1.0
    x = images(len(labels_list))
    config = LossConfig(**loss_kwargs)
    old_loss = PHDNetMultiTaskLoss(**config.model_dump())
    new_loss = CompositeLoss(config)

    results = []
    for model, is_new in zip(build_pair(name), (False, True)):
        if loc_only:
            if freeze:  # stage 2 of train_v3
                model.requires_grad_(False)
                model.localization_head.requires_grad_(True)
            model.eval()
            model.localization_head.train()
        else:
            model.train()
        torch.manual_seed(7)
        context = torch.autocast("cpu", dtype=torch.bfloat16) if autocast else nullcontext()
        with context:
            out = model(x)
            kwargs = dict(mask_targets=masks, has_mask=has_mask, is_sbi=is_sbi, loc_only=loc_only,
                          classifier=model.classify_from_pooled)
            loss = new_loss(out, labels, **kwargs) if is_new else old_loss(out, labels, **kwargs)
        total = loss.total if is_new else loss["total_loss"]
        if total.requires_grad:
            total.backward()
        results.append((model, out, loss, total.detach()))

    (old, old_out, old_parts, old_total), (new, new_out, new_parts, new_total) = results
    assert_same_outputs(old_out, new_out)
    assert torch.equal(old_total, new_total)
    assert new_parts.parts == {
        "bce": old_parts["bce_loss"], "ccm": old_parts["ccm_loss"], "localization": old_parts["dice_loss"],
        "rrr": old_parts["rrr_loss"], "weak_mask": old_parts["weak_mask_loss"],
    }
    assert ("localization" in new_parts.evaluated) == old_parts["dice_evaluated"]
    for (key, p), (_, q) in zip(old.named_parameters(), new.named_parameters()):
        assert (p.grad is None) == (q.grad is None), key
        assert p.grad is None or torch.equal(p.grad, q.grad), key
    assert_same_tensors(dict(old.named_buffers()), dict(new.named_buffers()))
    return new_parts


def loss_for(name):
    # train_v3 zeroes the CCM weight for these two ablations.
    return {"lambda_ccm": 0.0} if name in ("no_ccm", "baseline") else {}


@pytest.mark.parametrize("name", VARIANTS)
def test_train_step(name):
    result = train_step(name, **loss_for(name))
    # The baseline has no mask head, but RRR only needs the class evidence map, so it still applies.
    expected = {"bce", "ccm", "rrr"} if name == "baseline" else {"bce", "ccm", "localization", "rrr", "weak_mask"}
    assert result.evaluated == expected


@pytest.mark.parametrize("name", [n for n in VARIANTS if n != "baseline"])
def test_train_step_bce_dice(name):
    train_step(name, loc_loss_mode="bce_dice", **loss_for(name))


@pytest.mark.parametrize("name", [n for n in VARIANTS if n != "baseline"])
def test_loc_only_stage(name):
    result = train_step(name, loc_only=True, **loss_for(name))
    assert result.evaluated == {"localization", "weak_mask"}


@pytest.mark.parametrize("batch", [b for b in BATCHES if b != "mixed"])
@pytest.mark.parametrize("mode", ["composite", "bce_dice"])
def test_edge_batches(batch, mode):
    train_step("full", batch=batch, loc_loss_mode=mode)


def test_loc_only_without_freezing():
    train_step("full", loc_only=True, freeze=False)


@pytest.mark.parametrize("weights", [
    {"lambda_rrr": 0.0, "lambda_weak_mask": 0.0},
    {"lambda_dice": 0.0, "lambda_rrr": 0.0, "lambda_weak_mask": 0.0},
    {"lambda_rrr": 0.0},
    {"lambda_weak_mask": 0.0},
    {"label_smoothing": 0.0},
])
def test_loss_settings(weights):
    train_step("full", **weights)


@pytest.mark.parametrize("loc_only", [False, True])
def test_bfloat16_autocast(loc_only):
    # oneDNN has no bf16 backward on every CPU; the native kernels are used for both sides.
    previous = torch.backends.mkldnn.enabled
    torch.backends.mkldnn.enabled = False
    try:
        train_step("full", autocast=True, loc_only=loc_only)
    finally:
        torch.backends.mkldnn.enabled = previous


@pytest.mark.parametrize("name", ["full", "classical_freq", "baseline"])
def test_pretrained_initialisation(name):
    old, new = build_pair(name, pretrained=True)
    assert old.backbone_pretrained
    assert_same_tensors(old.state_dict(), new.state_dict())


def test_meso4():
    torch.manual_seed(42)
    old = _Meso4Wrapper(Meso4())
    torch.manual_seed(42)
    new = build_model(Meso4Config())
    assert_same_tensors(old.state_dict(), new.state_dict())
    x = images(4)
    for training in (True, False):
        old.train(training), new.train(training)
        torch.manual_seed(7)
        a = old(x)
        torch.manual_seed(7)
        b = new(x)
        assert_same_outputs(a, b)
        a["logits"].sum().backward(), b.logits.sum().backward()
        assert_same_tensors({k: p.grad for k, p in old.named_parameters()}, {k: p.grad for k, p in new.named_parameters()})
        assert_same_tensors(dict(old.named_buffers()), dict(new.named_buffers()))
