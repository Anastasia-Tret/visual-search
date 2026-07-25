import torch
import torch.nn as nn
import torch.nn.functional as F


def pairwise_distance(emb):
    # emb L2-нормированы -> ||a-b||^2 = 2 - 2*(a·b)
    sim = emb @ emb.t()
    dist_sq = torch.clamp(2.0 - 2.0 * sim, min=0.0)
    return torch.sqrt(dist_sq + 1e-12)


class BatchHardTripletLoss(nn.Module):
    """Batch-hard triplet (Hermans et al., 2017) — база из ReID.
    Для каждого якоря беру самый далёкий позитив и самый близкий негатив в батче."""
    def __init__(self, margin=0.2):
        super().__init__()
        self.margin = margin

    def forward(self, emb, labels):
        dist = pairwise_distance(emb)
        labels = labels.view(-1, 1)
        eye = torch.eye(dist.size(0), dtype=torch.bool, device=dist.device)
        pos_mask = (labels == labels.t()) & ~eye   # Свои, кроме самого себя
        neg_mask = labels != labels.t()

        pos = dist.clone(); pos[~pos_mask] = -1.0
        hardest_pos = pos.max(dim=1)[0]            # Дальний позитив

        neg = dist.clone(); neg[~neg_mask] = float("inf")
        hardest_neg = neg.min(dim=1)[0]            # Близкий негатив

        return F.relu(hardest_pos - hardest_neg + self.margin).mean()
