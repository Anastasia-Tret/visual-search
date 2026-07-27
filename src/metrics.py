import faiss
import numpy as np
from collections import Counter


def recall_at_k(embeddings, labels, ks=(1, 10, 100)):
    """Recall@K: доля query, у которых среди top-K есть так 
    назваемый одноклассник (self исключён)."""
    embeddings = np.ascontiguousarray(embeddings.astype("float32"))
    faiss.normalize_L2(embeddings)
    n, d = embeddings.shape
    index = faiss.IndexFlatIP(d)
    index.add(embeddings)
    maxk = max(ks)
    _, idx = index.search(embeddings, maxk + 1)
    hits = {k: 0 for k in ks}
    for i in range(n):
        neigh = idx[i][idx[i] != i][:maxk]
        same = labels[neigh] == labels[i]
        for k in ks:
            if same[:k].any():
                hits[k] += 1
    return {f"R@{k}": hits[k] / n for k in ks}


def map_at_r(embeddings, labels):
    """mAP@R (Musgrave et al., 2020). Для каждого query R = число одноклассников
    (кроме self); AP@R по top-R выдачи. Строже Recall@1 и не насыщается."""
    embeddings = np.ascontiguousarray(embeddings.astype("float32"))
    faiss.normalize_L2(embeddings)
    n, d = embeddings.shape
    index = faiss.IndexFlatIP(d)
    index.add(embeddings)

    counts = Counter(labels.tolist())
    search_k = min(max(counts.values()) + 1, 2048)  # Хватает на самый крупный класс
    _, I = index.search(embeddings, search_k)

    total, valid = 0.0, 0
    for i in range(n):
        R = counts[labels[i]] - 1                    # "Одноклассники" без self
        if R <= 0:
            continue
        neigh = I[i][I[i] != i][:R]                  # top-R выдачи
        same = labels[neigh] == labels[i]
        num_correct, ap = 0, 0.0
        for j in range(len(same)):
            if same[j]:
                num_correct += 1
                ap += num_correct / (j + 1)          # precision@(j+1) при попадании
        total += ap / R
        valid += 1
    return total / max(valid, 1)





