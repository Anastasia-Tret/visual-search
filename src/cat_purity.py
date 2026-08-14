import argparse
import numpy as np
import faiss

from .dataset import parse_sop, category_of
from .model import build_eval_transform
from .extract import embed_dataset
from .eval import load_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/Stanford_Online_Products")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--k", type=int, default=10)
    args = ap.parse_args()
    device = "cuda"

    model, tag = load_model(args.ckpt, device)
    tf = build_eval_transform(model.backbone)

    paths, labels = parse_sop(args.root, args.split)
    cat_names = sorted({category_of(p) for p in paths})
    name_to_idx = {c: i for i, c in enumerate(cat_names)}
    cat_idx = np.array([name_to_idx[category_of(p)] for p in paths])

    emb, _ = embed_dataset(model, paths, labels, tf, device=device)
    emb = np.ascontiguousarray(emb.astype("float32"))
    faiss.normalize_L2(emb)
    index = faiss.IndexFlatIP(emb.shape[1])
    index.add(emb)
    _, I = index.search(emb, args.k + 1)

    n = emb.shape[0]
    purity = 0.0
    for i in range(n):
        neigh = I[i][I[i] != i][:args.k]        # top-k без self
        purity += (cat_idx[neigh] == cat_idx[i]).mean()
    purity /= n
    print(f"=========== {tag} ===========")
    print(f"Category-purity@{args.k}: {purity*100:.2f}%  "
          f"(доля top-{args.k} соседей той же super-категории)")


if __name__ == "__main__":
    main()




