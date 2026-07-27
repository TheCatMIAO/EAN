import torch
import torch.nn as nn
from src.core.registry import LOSSES



@LOSSES.register("MaskedMSE")
class MaskedMSELoss(nn.Module):
    def __init__(self, reduction='mean'):
        super().__init__()
        self.reduction = reduction
        self.mse = nn.MSELoss(reduction='none')

    def forward(self, pred, target):

        mask = ~torch.isnan(target)



        target_safe = torch.where(mask, target, torch.zeros_like(target))

        loss = self.mse(pred, target_safe)


        loss = loss * mask.float()

        if self.reduction == 'mean':

            return loss.sum() / (mask.sum() + 1e-8)
        elif self.reduction == 'sum':
            return loss.sum()
        return loss


@LOSSES.register("MaskedBCEWithLogits")
class MaskedBCEWithLogitsLoss(nn.Module):
    """Masked BCE for multi-task classification with NaN labels.

    Use when the model emits ``(B, K)`` logits and target carries NaN for
    endpoints that were not measured for a given molecule (Tox21 / ToxCast /
    SIDER / ClinTox / MUV). NaN positions contribute zero loss; the mean is
    over the actually-labelled entries, not over the full ``B * K`` grid.

    Mirrors ``MaskedMSE``'s API for symmetry — drop into any DLTrainer config
    via ``loss: type: MaskedBCEWithLogits``.
    """

    def __init__(self, reduction='mean', pos_weight=None):
        super().__init__()
        self.reduction = reduction
        if pos_weight is not None:
            self.register_buffer("pos_weight", torch.as_tensor(pos_weight, dtype=torch.float32))
        else:
            self.pos_weight = None
        # 'none' so we can mask before reducing
        self.bce = nn.BCEWithLogitsLoss(reduction='none', pos_weight=self.pos_weight)

    def forward(self, pred, target):
        mask = ~torch.isnan(target)
        target_safe = torch.where(mask, target, torch.zeros_like(target))
        loss = self.bce(pred, target_safe)
        loss = loss * mask.float()

        if self.reduction == 'mean':
            return loss.sum() / (mask.sum() + 1e-8)
        elif self.reduction == 'sum':
            return loss.sum()
        return loss
