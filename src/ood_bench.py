import argparse
import numpy as np
import faiss
from sklearn.metrics import roc_auc_score

from .dataset import parse_sop, category_of
from .model import build_eval_transform
from .extract import embed_dataset
from .eval import load_model


def knn_ood_score(ref, queries, k, exclude_self=False):
    """OOD-скор = 1 - (косинус до k-го ближайшего соседа в референсе).
    Выше -> более OOD. exclude_self = True, когда queries совпадают с ref
    (ID-запрос ищет сам себя -> self отбрасывается). Входы нормируются внутри."""
    ref = np.ascontiguousarray(ref.astype("float32"))
    queries = np.ascontiguousarray(queries.astype("float32"))
    faiss.normalize_L2(ref)
    faiss.normalize_L2(queries)
    index = faiss.IndexFlatIP(ref.shape[1])
    index.add(ref)
    kk = k + 1 if exclude_self else k
    sims, _ = index.search(queries, kk)
    kth = sims[:, k] if exclude_self else sims[:, k - 1]
    return 1.0 - kth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/Stanford_Online_Products")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ood-cats", nargs="+", default=["stapler", "toaster", "kettle"])
    ap.add_argument("--ks", nargs="+", type=int, default=[1, 3, 5, 10, 20, 50])
    args = ap.parse_args()
    device = "cuda"

    model, tag = load_model(args.ckpt, device)
    tf = build_eval_transform(model.backbone)
    paths, labels = parse_sop(args.root, "test")
    cats = np.array([category_of(p) for p in paths])

    emb, _ = embed_dataset(model, paths, labels, tf, device=device)
    is_ood = np.isin(cats, args.ood_cats)
    ref, ood_q = emb[~is_ood], emb[is_ood]
    y = np.concatenate([np.zeros(len(ref)), np.ones(len(ood_q))])

    print(f"=========== OOD-бенчмарк [{tag}] ===========")
    print(f"OOD-категории: {args.ood_cats} | ID: {len(ref)}, OOD: {len(ood_q)}")
    print(f"{'k':<8}{'AUROC kNN-OOD':>16}")
    for k in args.ks:
        s_id = knn_ood_score(ref, ref, k, exclude_self=True)
        s_ood = knn_ood_score(ref, ood_q, k, exclude_self=False)
        auroc = roc_auc_score(y, np.concatenate([s_id, s_ood]))
        note = "  <- = max-sim (1-NN)" if k == 1 else ""
        print(f"k={k:<6}{auroc * 100:>14.2f}%{note}")


if __name__ == "__main__":
    main()



