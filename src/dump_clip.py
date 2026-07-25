import argparse
import json
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
import open_clip

from .dataset import parse_sop, ImageDataset


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/Stanford_Online_Products")
    ap.add_argument("--split", default="test")
    ap.add_argument("--out-dir", default="artifacts")
    ap.add_argument("--model", default="ViT-B-32")
    ap.add_argument("--pretrained", default="laion2b_s34b_b79k")
    args = ap.parse_args()
    device = "cuda"

    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)

    # CLIP кладёт фото и текст в одно пространство <- отсюда гибридный поиск
    model, _, preprocess = open_clip.create_model_and_transforms(
        args.model, pretrained=args.pretrained)
    model = model.to(device).eval()

    paths, labels = parse_sop(args.root, args.split)
    ds = ImageDataset(paths, labels, preprocess)  # Беру именно preprocess от CLIP
    dl = DataLoader(ds, batch_size=256, shuffle=False, num_workers=8, pin_memory=True)

    embs = []
    with torch.no_grad():
        for x, _ in tqdm(dl, desc="CLIP-эмбеддинги"):
            x = x.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda"):
                feat = model.encode_image(x)
            feat = F.normalize(feat.float(), dim=1)  # Нормирую для косинуса
            embs.append(feat.cpu().numpy())
    emb = np.concatenate(embs).astype("float32")

    np.save(out / f"{args.split}_clip_emb.npy", emb)
    meta = {"model": args.model, "pretrained": args.pretrained, "dim": int(emb.shape[1])}
    (out / "clip_meta.json").write_text(json.dumps(meta), encoding="utf-8")

    print("=========== CLIP-эмбеддинги выгружены ===========")
    print(f"Модель: {args.model} / {args.pretrained}")
    print(f"Форма: {emb.shape}, размер: {emb.nbytes / 1024**2:.1f} МБ")


if __name__ == "__main__":
    main()



