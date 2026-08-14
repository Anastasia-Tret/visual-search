import argparse
import json
import numpy as np
import faiss
from sklearn.linear_model import LogisticRegression

from .dataset import parse_sop, category_of
from .model import build_eval_transform
from .extract import embed_dataset
from .eval import load_model


def ece(probs, labels, n_bins=15):
    """Expected Calibration Error: взвешенное |точность - уверенность| по бинам."""
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    e = 0.0
    for i in range(n_bins):
        m = (probs > bins[i]) & (probs <= bins[i + 1])
        if m.sum() == 0:
            continue
        e += (m.sum() / len(probs)) * abs(labels[m].mean() - probs[m].mean())
    return e


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/Stanford_Online_Products")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--ood-cats", nargs="+", default=["stapler", "toaster", "kettle"])
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="calibration.json")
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
    ref = np.ascontiguousarray(emb[~is_ood])
    ood_q = np.ascontiguousarray(emb[is_ood])
    index = faiss.IndexFlatIP(ref.shape[1])
    index.add(ref)

    sims_id, _ = index.search(ref, 2)          # self в столбце 0 -> беру столбец 1
    sims_ood, _ = index.search(ood_q, 1)
    score = np.concatenate([sims_id[:, 1], sims_ood[:, 0]]).astype("float64")
    y = np.concatenate([np.ones(len(ref)), np.zeros(len(ood_q))])  # 1 = в каталоге

    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(y))
    half = len(y) // 2
    fit, test = perm[:half], perm[half:]

    lr = LogisticRegression()
    lr.fit(score[fit].reshape(-1, 1), y[fit])
    a, b = float(lr.coef_[0][0]), float(lr.intercept_[0])
    p_cal = lr.predict_proba(score[test].reshape(-1, 1))[:, 1]
    p_raw = np.clip(score[test], 0.0, 1.0)     # Сырой косинус как «вероятность» (наивно)

    json.dump({"platt_a": a, "platt_b": b, "ood_cats": args.ood_cats},
              open(args.out, "w"))

    print(f"=========== Калибровка [{tag}] ===========")
    print(f"ID: {len(ref)}, OOD: {len(ood_q)} | fit/test = {len(fit)}/{len(test)}")
    print(f"Platt: P(в каталоге) = sigmoid({a:.2f}*cos + {b:.2f})")
    print(f"ECE сырой косинус: {ece(p_raw, y[test])*100:.2f}%")
    print(f"ECE после Platt:   {ece(p_cal, y[test])*100:.2f}%")
    print(f"Параметры -> {args.out}")


if __name__ == "__main__":
    main()




