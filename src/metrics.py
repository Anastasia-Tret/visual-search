import faiss
import numpy as np


def recall_at_k(embeddings, labels, ks=(1, 10, 100)):
    """Протокол SOP: каждое тестовое фото <- и query, и часть gallery.
    Для каждого query ищу соседей среди всех остальных (self исключаю).
    R@k = доля query, у которых среди top-k есть хотя бы один того же класса.
    """
    embeddings = np.ascontiguousarray(embeddings.astype("float32"))
    faiss.normalize_L2(embeddings)  # Подстраховываюсь, если не нормировано

    n, d = embeddings.shape
    index = faiss.IndexFlatIP(d)    # Inner product по нормированным = косинус
    index.add(embeddings)

    maxk = max(ks)
    _, idx = index.search(embeddings, maxk + 1)  # +1: первый сосед <- сам query

    hits = {k: 0 for k in ks}
    for i in range(n):
        neigh = idx[i]
        neigh = neigh[neigh != i][:maxk]   # Выкидываю self по id, не по позиции
        same = labels[neigh] == labels[i]
        for k in ks:
            if same[:k].any():
                hits[k] += 1
    return {f"R@{k}": hits[k] / n for k in ks}



