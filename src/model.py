import math
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import transforms as T


def build_backbone(name="resnet50", pretrained=True):
    return timm.create_model(name, pretrained=pretrained, num_classes=0)


class GeM(nn.Module):
    """Generalized Mean Pooling (Radenovic et al., 2018). Обучаемый p:
    p=1 <- среднее, p->inf <- max. Компромисс полезен для retrieval."""
    def __init__(self, p=3.0, eps=1e-6):
        super().__init__()
        self.p = nn.Parameter(torch.ones(1) * p)
        self.eps = eps

    def forward(self, x):  # x: (B, C, H, W)
        x = x.clamp(min=self.eps).pow(self.p)
        x = F.adaptive_avg_pool2d(x, 1).pow(1.0 / self.p)
        return x.flatten(1)  # (B, C)


class EmbeddingNet(nn.Module):
    """Backbone -> пулинг -> проекция в emb_dim -> L2-норма.
    pooling='avg' <- встроенный avg-пул timm (как на условной 2 неделе, совместимо со старым чекпойнтом).
    pooling='gem' <- GeM поверх карт признаков."""
    def __init__(self, backbone="resnet50", emb_dim=512, pretrained=True, pooling="avg"):
        super().__init__()
        self.pooling = pooling
        if pooling == "gem":
            self.backbone = timm.create_model(backbone, pretrained=pretrained,
                                              num_classes=0, global_pool="")
            self.pool = GeM()
        else:
            self.backbone = timm.create_model(backbone, pretrained=pretrained,
                                              num_classes=0)
            self.pool = None
        self.proj = nn.Linear(self.backbone.num_features, emb_dim)

    def forward(self, x):
        feat = self.backbone(x)
        if self.pool is not None:
            feat = self.pool(feat)
        return F.normalize(self.proj(feat), dim=1)


class ArcFace(nn.Module):
    """Additive Angular Margin head (Deng et al., 2019).
    Нормирую эмбеддинги и веса классов, добавляю угловой margin m к целевому
    классу и масштабирую логиты на s. Отдаю логиты для CrossEntropy."""
    def __init__(self, emb_dim, num_classes, s=30.0, m=0.5, easy_margin=False):
        super().__init__()
        self.W = nn.Parameter(torch.empty(num_classes, emb_dim))
        nn.init.xavier_normal_(self.W)
        self.s, self.m = s, m
        self.cos_m, self.sin_m = math.cos(m), math.sin(m)
        self.th = math.cos(math.pi - m)        # Порог монотонности cos(theta+m)
        self.mm = math.sin(math.pi - m) * m    # Линейная ветка за порогом
        self.easy_margin = easy_margin

    def forward(self, emb, labels):
        cosine = emb @ F.normalize(self.W, dim=1).t()
        cosine = cosine.clamp(-1 + 1e-7, 1 - 1e-7)
        sine = torch.sqrt(1.0 - cosine.pow(2))
        phi = cosine * self.cos_m - sine * self.sin_m   # cos(theta + m)
        if self.easy_margin:
            phi = torch.where(cosine > 0, phi, cosine)
        else:
            phi = torch.where(cosine > self.th, phi, cosine - self.mm)
        one_hot = F.one_hot(labels, cosine.size(1)).float()
        logits = one_hot * phi + (1.0 - one_hot) * cosine
        return logits * self.s


def get_normalization(model):
    cfg = timm.data.resolve_model_data_config(model)
    return cfg["mean"], cfg["std"], cfg["input_size"][-1]


def build_eval_transform(model):
    cfg = timm.data.resolve_model_data_config(model)
    return timm.data.create_transform(**cfg, is_training=False)


def build_train_transform(mean, std, size=224):
    return T.Compose([
        T.RandomResizedCrop(size, scale=(0.5, 1.0)),
        T.RandomHorizontalFlip(),
        T.ToTensor(),
        T.Normalize(mean, std),
    ])



