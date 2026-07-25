import argparse
import json
import random
from collections import defaultdict
from pathlib import Path
import numpy as np
from PIL import Image
import faiss
from tqdm import tqdm

from .dataset import parse_sop


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/Stanford_Online_Products")
    ap.add_argument("--art-dir", default="artifacts")
    ap.add_argument("--split", default="test")
    ap.add_argument("--n-gallery", type=int, default=6000)
    ap.add_argument("--thumb", type=int, default=224)
    ap.add_argument("--quality", type=int, default=85)
    ap.add_argument("--out-dir", default="demo_assets")
    args = ap.parse_args()

    out = Path(args.out_dir)
    (out / "thumbs").mkdir(parents=True, exist_ok=True)

    paths, labels = parse_sop(args.root, args.split)
    labels = np.asarray(labels)
    arc = np.load(f"{args.art_dir}/{args.split}_emb.npy").astype("float32")
    clip = np.load(f"{args.art_dir}/{args.split}_clip_emb.npy").astype("float32")

    by_class = defaultdict(list)
    for i, l in enumerate(labels):
        by_class[int(l)].append(i)
    classes = sorted(by_class)
    random.Random(42).shuffle(classes)
    selected = []
    for c in classes:
        selected.extend(by_class[c])
        if len(selected) >= args.n_gallery:
            break
    selected = np.array(selected[:args.n_gallery])

    manifest = []
    for new_id, idx in enumerate(tqdm(selected, desc="Миниатюры")):
        img = Image.open(paths[idx]).convert("RGB")
        img.thumbnail((args.thumb, args.thumb))
        fn = f"{new_id:06d}.jpg"
        img.save(out / "thumbs" / fn, "JPEG", quality=args.quality)
        # Категорию беру из имени папки SOP: 'cabinet_final' -> 'cabinet'
        cat = Path(paths[idx]).parent.name.replace("_final", "")
        manifest.append({"file": fn, "label": int(labels[idx]), "category": cat})

    g_arc = np.ascontiguousarray(arc[selected]); faiss.normalize_L2(g_arc)
    g_clip = np.ascontiguousarray(clip[selected]); faiss.normalize_L2(g_clip)
    np.save(out / "gallery_arcface.npy", g_arc)
    np.save(out / "gallery_clip.npy", g_clip)

    index = faiss.IndexHNSWFlat(g_arc.shape[1], 32)
    index.hnsw.efConstruction = 80
    index.add(g_arc)
    index.hnsw.efSearch = 64
    faiss.write_index(index, str(out / "gallery_hnsw.faiss"))

    (out / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    cats = sorted(set(m["category"] for m in manifest))
    thumbs_mb = sum(f.stat().st_size for f in (out / "thumbs").glob("*.jpg")) / 1024**2
    print("=========== Ассеты демо готовы ===========")
    print(f"Товаров: {len(selected)}, категорий: {len(cats)} -> {cats}")
    print(f"Миниатюры: {thumbs_mb:.1f} МБ")


if __name__ == "__main__":
    main()




