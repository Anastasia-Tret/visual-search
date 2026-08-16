import math
import torch
from src.model import ArcFace, EmbeddingNet


def test_arcface_applies_margin_to_target():
    af = ArcFace(emb_dim=2, num_classes=2, s=10.0, m=0.5)
    with torch.no_grad():
        af.W.copy_(torch.tensor([[1., 0.], [0., 1.]]))
    emb = torch.tensor([[0.8, 0.6]])          # cos к класс0 = 0.8 (не 1) -> без clamp
    logits = af(emb, torch.tensor([0]))
    theta = math.acos(0.8)
    # Целевой класс: s*cos(theta + m) -> margin применён
    assert abs(logits[0, 0].item() - 10 * math.cos(theta + 0.5)) < 1e-4
    # Чужой класс: s*cos = 10*0.6 -> margin не применён
    assert abs(logits[0, 1].item() - 10 * 0.6) < 1e-4


def test_embedding_is_l2_normalized():
    m = EmbeddingNet(backbone="resnet50", emb_dim=512, pretrained=False, pooling="avg").eval()
    with torch.no_grad():
        e = m(torch.randn(2, 3, 224, 224))
    assert e.shape == (2, 512)
    assert torch.allclose(e.norm(dim=1), torch.ones(2), atol=1e-4)



