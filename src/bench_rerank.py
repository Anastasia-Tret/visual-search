import argparse
import numpy as np
import faiss

from .rerank import rerank_shortlist


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--art-dir", default="artifacts")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n-queries", type=int, default=5000)  # Случайная подвыборка запросов
    ap.add_argument("--shortlist", type=int, default=100)   # M кандидатов от HNSW/Flat
    ap.add_argument("--k1", type=int, default=20)
    ap.add_argument("--k2", type=int, default=6)
    ap.add_argument("--lambda-value", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    emb = np.load(f"{args.art_dir}/{args.split}_emb.npy").astype("float32")
    lab = np.load(f"{args.art_dir}/{args.split}_labels.npy")
    faiss.normalize_L2(emb)
    emb = np.ascontiguousarray(emb)
    n, d = emb.shape

    index = faiss.IndexFlatIP(d)   # Точный шортлист, чтобы мерить эффект чисто от re-ranking
    index.add(emb)

    rng = np.random.default_rng(args.seed)
    queries = rng.choice(n, size=min(args.n_queries, n), replace=False)
    M = args.shortlist

    # Достаю top-(M+1), убираю self -> M кандидатов
    _, nbrs = index.search(emb[queries], M + 1)

    before = {1: 0, 10: 0}
    after = {1: 0, 10: 0}
    for qi, q in enumerate(queries):
        cand = nbrs[qi]
        cand = cand[(cand != q) & (cand >= 0)][:M]
        cand_lab = lab[cand]
        # До: порядок по косинусу (как выдал Flat)
        for k in (1, 10):
            if (cand_lab[:k] == lab[q]).any():
                before[k] += 1
        # После: k-reciprocal переупорядочивание шортлиста
        order = rerank_shortlist(emb[q], emb[cand], args.k1, args.k2, args.lambda_value)
        rr_lab = cand_lab[order]
        for k in (1, 10):
            if (rr_lab[:k] == lab[q]).any():
                after[k] += 1

    nq = len(queries)
    print(f"База: {n} векторов, запросов: {nq}, шортлист M={M}, "
          f"k1={args.k1} k2={args.k2} lambda={args.lambda_value}")
    print("\n=========== Re-ranking: до <-> после ===========")
    print(f"{'Метрика':<8}{'До':>10}{'После':>10}{'Δ':>10}")
    for k in (1, 10):
        b, a = before[k] / nq * 100, after[k] / nq * 100
        print(f"{'R@' + str(k):<8}{b:>10.2f}{a:>10.2f}{a - b:>+10.2f}")


if __name__ == "__main__":
    main()




