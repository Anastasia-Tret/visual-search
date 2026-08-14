import argparse
import numpy as np
import faiss
from sklearn.metrics import roc_auc_score

from .dataset import parse_sop, category_of
from .model import build_eval_transform
from .extract import embed_dataset
from .eval import load_model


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
    emb = np.ascontiguousarray(emb.astype("float32"))
    faiss.normalize_L2(emb)

    is_ood = np.isin(cats, args.ood_cats)
    ref = np.ascontiguousarray(emb[~is_ood])       # in-catalog референс = ID-запросы
    ood_q = np.ascontiguousarray(emb[is_ood])      # OOD-запросы

    index = faiss.IndexFlatIP(ref.shape[1])
    index.add(ref)

    maxk = max(args.ks)
    sims_id, _ = index.search(ref, maxk + 1)        # self в столбце 0
    sims_ood, _ = index.search(ood_q, maxk)

    y = np.concatenate([np.zeros(len(ref)), np.ones(len(ood_q))])
    print(f"=========== OOD-бенчмарк [{tag}] ===========")
    print(f"OOD-категории: {args.ood_cats} | ID: {len(ref)}, OOD: {len(ood_q)}")
    print(f"{'k':<8}{'AUROC kNN-OOD':>16}")
    for k in args.ks:
        knn_id = 1.0 - sims_id[:, k]                # k-й сосед (после self)
        knn_ood = 1.0 - sims_ood[:, k - 1]
        auroc = roc_auc_score(y, np.concatenate([knn_id, knn_ood]))
        note = "  <- = max-sim (1-NN)" if k == 1 else ""
        print(f"k={k:<6}{auroc*100:>14.2f}%{note}")


if __name__ == "__main__":
    main()




