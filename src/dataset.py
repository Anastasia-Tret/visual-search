import random
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset


def parse_sop(root, split):
    """Парсю Ebay_{train,test}.txt <- отдаю (пути, метки классов)."""
    root = Path(root)
    txt = root / f"Ebay_{split}.txt"
    paths, labels = [], []
    with open(txt) as f:
        next(f)  # Пропускаю заголовок
        for line in f:
            parts = line.split()
            if len(parts) < 4:
                continue
            paths.append(str(root / parts[3]))
            labels.append(int(parts[1]))
    assert len(paths) > 0, f"Пустой split: {txt}"
    return paths, labels


class ImageDataset(Dataset):
    """Универсальный датасет по спискам (пути, метки)."""
    def __init__(self, paths, labels, transform=None):
        self.paths, self.labels, self.transform = paths, labels, transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        # Привожу к RGB: в SOP есть grayscale-кадры
        img = Image.open(self.paths[i]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        return img, self.labels[i]


def make_train_val_split(paths, labels, n_val_classes=1000, seed=42):
    """Делю по КЛАССАМ: val-классы не пересекаются с train (честный отбор модели)."""
    classes = sorted(set(labels))
    random.Random(seed).shuffle(classes)
    val_classes = set(classes[:n_val_classes])
    tr_p, tr_l, va_p, va_l = [], [], [], []
    for p, l in zip(paths, labels):
        if l in val_classes:
            va_p.append(p); va_l.append(l)
        else:
            tr_p.append(p); tr_l.append(l)
    return (tr_p, tr_l), (va_p, va_l)
