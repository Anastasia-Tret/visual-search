import random
from collections import defaultdict
from torch.utils.data import Sampler


class PKSampler(Sampler):
    """Поток индексов блоками P*K: P классов по K фото.
    Использую с DataLoader(batch_size=P*K, drop_last=True)."""
    def __init__(self, labels, p=32, k=4, num_batches=1000):
        self.p, self.k, self.num_batches = p, k, num_batches
        self.by_class = defaultdict(list)
        for i, lab in enumerate(labels):
            self.by_class[int(lab)].append(i)
        self.classes = list(self.by_class.keys())
        assert len(self.classes) >= p, "Классов меньше, чем P"

    def __iter__(self):
        for _ in range(self.num_batches):
            for c in random.sample(self.classes, self.p):
                pool = self.by_class[c]
                # С заменой, если в классе фото меньше K (в SOP среднее ~5)
                picks = (random.sample(pool, self.k) if len(pool) >= self.k
                         else random.choices(pool, k=self.k))
                yield from picks

    def __len__(self):
        return self.num_batches * self.p * self.k
