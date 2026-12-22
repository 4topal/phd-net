"""phdnet vs src on the GPU under bf16 autocast, the setting of the real training runs."""

from __future__ import annotations

import pytest
import torch

from phdnet.losses import CompositeLoss, LossConfig
from phdnet.models import build_model
from phdnet.models.checkpoint import config_from_legacy
from src.phasefreq_net import PHDNet, PHDNetMultiTaskLoss

LEGACY_ARGS = {"model": "phdnet", "freq_drop_prob": 0.2, "disable_her": False, "disable_edge_guide": False}


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU: run with run.ps1 -Gpu")
@pytest.mark.parametrize("mode", ["full", "no_lfg", "classical_freq"])
def test_train_step_on_gpu(mode):
    """Repeated reference steps give the noise floor of the GPU kernels; the port must stay within it."""
    generator = torch.Generator().manual_seed(1)
    x = torch.rand(8, 3, 224, 224, generator=generator).cuda()
    labels = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1.0]).cuda()
    batch = dict(
        mask_targets=torch.zeros(8, 1, 224, 224).cuda(),
        has_mask=torch.tensor([1, 1, 1, 1, 1, 1, 0, 0]).bool().cuda(),
        is_sbi=torch.tensor([0, 0, 0, 0, 0, 1, 0, 0]).bool().cuda(),
    )
    batch["mask_targets"][4:6, :, 60:150, 50:160] = 1.0

    def step(port: bool):
        torch.manual_seed(42)
        model = build_model(config_from_legacy(LEGACY_ARGS, mode)) if port else PHDNet(ablation_mode=mode, use_pretrained_backbone=False)
        criterion = CompositeLoss(LossConfig()) if port else PHDNetMultiTaskLoss()
        model.cuda().train()
        torch.manual_seed(7)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            outputs = model(x)
            result = criterion(outputs, labels, classifier=model.classify_from_pooled, **batch)
        total = result.total if port else result["total_loss"]
        total.backward()
        return torch.cat([total.detach().float().view(1), *(p.grad.float().flatten() for p in model.parameters() if p.grad is not None)])

    first, again, port = step(False), step(False), step(True)
    noise = (first - again).abs().max().item()
    difference = (first - port).abs().max().item()
    print(f"\n[{mode}] loss {first[0].item():.6f}, reference vs itself {noise:.2e}, port vs reference {difference:.2e}")
    assert first.shape == port.shape
    assert difference <= max(2 * noise, 1e-7)
