import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import ImageDataset


@torch.no_grad()
def embed_dataset(model, paths, labels, transform, batch_size=256,
                  num_workers=8, device="cuda", use_amp=True):
    """Прогоняю (paths, labels) через модель, отдаю L2-нормированные эмбеддинги."""
    model.eval()
    dl = DataLoader(ImageDataset(paths, labels, transform), batch_size=batch_size,
                    shuffle=False, num_workers=num_workers, pin_memory=True)
    embs, labs = [], []
    for x, y in tqdm(dl, desc="Считаю эмбеддинги"):
        x = x.to(device, non_blocking=True)
        with torch.autocast(device_type="cuda", enabled=use_amp):
            out = model(x)
        out = F.normalize(out.float(), dim=1)  # Нормирую всегда (baseline и EmbeddingNet)
        embs.append(out.cpu().numpy())
        labs.append(np.asarray(y))
    return np.concatenate(embs).astype("float32"), np.concatenate(labs)
