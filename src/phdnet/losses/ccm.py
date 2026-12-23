"""Cross-manipulation contrastive loss on the normalised embeddings."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn.functional as F

from phdnet.losses.base import LOSS_TERMS, LossContext


def cross_manipulation_contrastive(
    embeddings: torch.Tensor,
    labels: torch.Tensor,
    is_sbi: torch.Tensor | None,
    margin: float,
    real_margin: float,
    temperature: float,
) -> torch.Tensor:
    z = F.normalize(embeddings, p=2, dim=-1)
    y = labels.view(-1)
    real_idx = torch.nonzero(y == 0, as_tuple=False).squeeze(-1)
    fake_idx = torch.nonzero(y == 1, as_tuple=False).squeeze(-1)

    loss_real = z.new_tensor(0.0)
    if real_idx.numel() >= 2:
        z_real = z[real_idx]
        sim_real = z_real @ z_real.t()
        off_diag = ~torch.eye(z_real.shape[0], dtype=torch.bool, device=z.device)
        loss_real = F.relu(real_margin - sim_real[off_diag]).square().mean()

    loss_sep = z.new_tensor(0.0)
    if real_idx.numel() >= 1 and fake_idx.numel() >= 1:
        sim_rf = z[real_idx] @ z[fake_idx].t()
        hinge_sep = F.relu(sim_rf - margin).square().mean()
        diff_scaled = torch.clamp((sim_rf - margin) / temperature, max=50.0)
        hard_neg = temperature * torch.log1p(torch.exp(diff_scaled).mean())
        loss_sep = hinge_sep + 0.5 * hard_neg

    loss_bridge = z.new_tensor(0.0)
    if is_sbi is not None:
        sbi_mask = is_sbi.bool().view(-1)
        df_idx = torch.nonzero((y == 1) & (~sbi_mask), as_tuple=False).squeeze(-1)
        sbi_idx = torch.nonzero((y == 1) & sbi_mask, as_tuple=False).squeeze(-1)
        if df_idx.numel() >= 1 and sbi_idx.numel() >= 1:
            sim_ds = z[df_idx] @ z[sbi_idx].t()
            loss_bridge = 0.25 * F.relu(0.35 - sim_ds).square().mean()

    return loss_real + loss_sep + loss_bridge


@LOSS_TERMS.register("ccm")
class CCMTerm:
    skipped_value = 0.0

    def __init__(self, config: Any) -> None:
        self.weight = config.lambda_ccm
        self.margin = config.ccm_margin
        self.real_margin = config.ccm_real_margin
        self.temperature = config.ccm_temp

    def __call__(self, context: LossContext, scale: float) -> torch.Tensor | None:
        if context.loc_only:
            return None
        embedding = context.outputs.embedding
        if embedding is None:
            if self.weight * scale == 0:
                return None
            raise ValueError("ccm has a non-zero weight but the model produces no embedding")
        # Evaluated even at weight 0: the zero gradients it leaves affect optimizer weight decay.
        return cross_manipulation_contrastive(
            embedding, context.labels.view(-1), context.is_sbi, self.margin, self.real_margin, self.temperature
        )
