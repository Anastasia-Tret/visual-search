import argparse
import time
import numpy as np
import faiss

NTHREADS = faiss.omp_get_max_threads()


def load_artifacts(art_dir, split):
    emb = np.load(f"{art_dir}/{split}_emb.npy").astype("float32")
    lab = np.load(f"{art_dir}/{split}_labels.npy")
    faiss.normalize_L2(emb)  # Подстраховка: работаю с единичными векторами
    return np.ascontiguousarray(emb), lab


def query_indices(n, nq, seed):
    """Какие векторы беру как запросы.

    nq <= 0 или nq >= n означает полный прогон: тогда числа напрямую сопоставимы
    с headline-метрикой из src/eval.py, которая считает по всем векторам.
    Подвыборку, если она нужна для скорости, беру случайной с фиксированным сидом:
    первые nq строк отсортированы по категориям, и замер по ним смещён - давал
    R@1 83.30 против 84.87 на полном наборе.
    """
    if nq <= 0 or nq >= n:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, nq, replace=False))


def recall_from_index(index, emb, lab, qidx, ks=(1, 10)):
    """Recall@K по меткам. Query исключаю из своей же выдачи по id.
    Галерея всегда полная, меняется только набор запросов."""
    maxk = max(ks)
    q = np.ascontiguousarray(emb[qidx])
    _, idx = index.search(q, maxk + 1)
    hits = {k: 0 for k in ks}
    for j, i in enumerate(qidx):
        neigh = idx[j]
        neigh = neigh[(neigh != i) & (neigh >= 0)][:maxk]  # Убираю self и пустые (-1)
        same = lab[neigh] == lab[i]
        for k in ks:
            if same[:k].any():
                hits[k] += 1
    return {k: hits[k] / len(qidx) for k in ks}


def latency_ms(index, emb, n_queries=1000, k=10):
    """Латентность одиночного запроса <- так как именно она важна в сервинге.
    Состав запросов здесь роли не играет, беру первые n_queries."""
    qs = np.ascontiguousarray(emb[:n_queries])
    t0 = time.perf_counter()
    for i in range(n_queries):
        index.search(qs[i:i + 1], k)
    return (time.perf_counter() - t0) / n_queries * 1000.0


def measure(name, index, emb, lab, qidx):
    faiss.omp_set_num_threads(NTHREADS)
    rec = recall_from_index(index, emb, lab, qidx)
    faiss.omp_set_num_threads(1)      # Латентность меряю в 1 поток <- честное сравнение структур
    lat = latency_ms(index, emb)
    faiss.omp_set_num_threads(NTHREADS)
    size_mb = len(faiss.serialize_index(index)) / 1024 ** 2
    return dict(name=name, r1=rec[1] * 100, r10=rec[10] * 100, lat=lat, size=size_mb)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--art-dir", default="artifacts")
    ap.add_argument("--split", default="test")
    ap.add_argument("--nq", type=int, default=0,
                    help="Сколько векторов брать как запросы; 0 = все (сопоставимо с eval)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--nlist", type=int, default=1024)
    args = ap.parse_args()

    emb, lab = load_artifacts(args.art_dir, args.split)
    n, d = emb.shape
    qidx = query_indices(n, args.nq, args.seed)
    suffix = "" if len(qidx) == n else f" (случайная подвыборка, seed={args.seed})"
    print(f"База: {n} векторов x {d}-d, потоков FAISS: {NTHREADS}, "
          f"запросов для recall: {len(qidx)}{suffix}")
    rows = []

    # ---- 1. Flat <- точный перебор, эталон качества и верхняя граница латентности
    flat = faiss.IndexFlatIP(d)
    flat.add(emb)
    rows.append(measure("Flat (точный)", flat, emb, lab, qidx))

    # ---- 2. IVF-Flat <- смотрю только nprobe ближайших ячеек из nlist
    quant = faiss.IndexFlatIP(d)
    ivf = faiss.IndexIVFFlat(quant, d, args.nlist, faiss.METRIC_INNER_PRODUCT)
    ivf.train(emb)
    ivf.add(emb)
    for nprobe in (1, 4, 8, 16, 32):
        ivf.nprobe = nprobe
        rows.append(measure(f"IVF nlist={args.nlist} nprobe={nprobe}", ivf, emb, lab, qidx))

    # ---- 3. HNSW <- граф. Метрика L2: для единичных векторов
    # ||a-b||^2 = 2 - 2*cos, то есть ранжирование совпадает с косинусным
    hnsw = faiss.IndexHNSWFlat(d, 32)
    hnsw.hnsw.efConstruction = 80
    hnsw.add(emb)
    for ef in (16, 32, 64, 128):
        hnsw.hnsw.efSearch = ef
        rows.append(measure(f"HNSW M=32 efSearch={ef}", hnsw, emb, lab, qidx))

    # ---- 4. IVFPQ <- сжатие: 512 float32 (2048 Б) -> 64 кода по 8 бит (64 Б)
    quant2 = faiss.IndexFlatIP(d)
    ivfpq = faiss.IndexIVFPQ(quant2, d, args.nlist, 64, 8, faiss.METRIC_INNER_PRODUCT)
    ivfpq.train(emb)
    ivfpq.add(emb)
    for nprobe in (8, 32):
        ivfpq.nprobe = nprobe
        rows.append(measure(f"IVFPQ m=64 nprobe={nprobe}", ivfpq, emb, lab, qidx))

    # ---- Сводная таблица
    base_lat = rows[0]["lat"]
    base_r1 = rows[0]["r1"]
    print("\n=========== Компромисс latency <-> recall <-> память ===========")
    print(f"{'Индекс':<32}{'R@1':>8}{'R@10':>8}{'мс/запрос':>12}{'ускор.':>9}{'размер, МБ':>12}{'dR@1':>8}")
    print("-" * 89)
    for r in rows:
        print(f"{r['name']:<32}{r['r1']:>8.2f}{r['r10']:>8.2f}{r['lat']:>12.3f}"
              f"{base_lat / r['lat']:>8.1f}x{r['size']:>12.1f}{r['r1'] - base_r1:>8.2f}")


if __name__ == "__main__":
    main()
