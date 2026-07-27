import random
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset


def parse_sop(root, split):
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


def category_of(path):
    # 'cabinet_final' -> 'cabinet' (super-class SOP из имени папки)
    return Path(path).parent.name.replace("_final", "")


class ImageDataset(Dataset):
    """labels2 (опц.) — вторая метка (категория) для мультизадачности."""
    def __init__(self, paths, labels, transform=None, labels2=None):
        self.paths = paths
        self.labels = labels
        self.labels2 = labels2
        self.transform = transform

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, i):
        img = Image.open(self.paths[i]).convert("RGB")
        if self.transform is not None:
            img = self.transform(img)
        if self.labels2 is not None:
            return img, self.labels[i], self.labels2[i]
        return img, self.labels[i]


def make_train_val_split(paths, labels, n_val_classes=1000, seed=42):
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




