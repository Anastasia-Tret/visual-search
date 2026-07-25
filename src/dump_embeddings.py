import argparse
import json
from pathlib import Path
import numpy as np

from .dataset import parse_sop
from .model import build_eval_transform
from .extract import embed_dataset
from .eval import load_model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/Stanford_Online_Products")
    ap.add_argument("--ckpt", default="best_arcface_v2.pth")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out-dir", default="artifacts")
    args = ap.parse_args()
    device = "cuda"

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    model, tag = load_model(args.ckpt, device)
    backbone = model.backbone if hasattr(model, "backbone") else model
    tf = build_eval_transform(backbone)

    paths, labels = parse_sop(args.root, args.split)
    emb, lab = embed_dataset(model, paths, labels, tf, device=device)

    np.save(out / f"{args.split}_emb.npy", emb)
    np.save(out / f"{args.split}_labels.npy", lab)
    (out / f"{args.split}_paths.json").write_text(json.dumps(paths), encoding="utf-8")

    print(f"=========== Выгрузка эмбеддингиов завершена ({tag}) ===========")
    print(f"Форма: {emb.shape}, классов: {len(set(lab.tolist()))}")
    print(f"Размер в памяти: {emb.nbytes / 1024**2:.1f} МБ")
    print(f"Каталог: {out.resolve()}")


if __name__ == "__main__":
    main()



