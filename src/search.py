import json
import math
from pathlib import Path
from collections import Counter
import numpy as np
import torch
import faiss

from .model import build_eval_transform
from .eval import load_model


class VisualSearch:
    """Инкапсулирует модель + галерею + калибровку. Отдаёт: файлы, P(в каталоге),
    max_cos, доминирующую категорию и её долю."""
    def __init__(self, ckpt, assets="demo_assets", calib="calibration.json", device="cpu"):
        self.device = device
        self.model, _ = load_model(ckpt, device)
        self.tf = build_eval_transform(self.model.backbone)
        A = Path(assets)
        manifest = json.loads((A / "manifest.json").read_text(encoding="utf-8"))
        self.thumbs = [str((A / "thumbs" / m["file"]).resolve()) for m in manifest]
        self.cats = [m.get("category", "?") for m in manifest]
        self.index = faiss.read_index(str(A / "gallery_hnsw.faiss"))
        self.index.hnsw.efSearch = 64
        c = json.loads(Path(calib).read_text())
        self.a, self.b = c["platt_a"], c["platt_b"]

    @torch.no_grad()
    def embed(self, img):
        x = self.tf(img.convert("RGB")).unsqueeze(0).to(self.device)
        e = self.model(x).cpu().numpy().astype("float32")
        faiss.normalize_L2(e)
        return np.ascontiguousarray(e)

    def search(self, img, topk=12):
        e = self.embed(img)
        D, I = self.index.search(e, topk)
        idx = [i for i in I[0] if i >= 0]
        max_cos = float(np.clip(1.0 - D[0][0] / 2.0, -1.0, 1.0))    # L2^2 -> косинус
        p_in = 1.0 / (1.0 + math.exp(-(self.a * max_cos + self.b)))  # Platt -> вероятность
        cats = [self.cats[i] for i in idx]
        cat, cnt = Counter(cats).most_common(1)[0]
        return [self.thumbs[i] for i in idx], p_in, max_cos, cat, cnt / len(cats)



