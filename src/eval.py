import argparse
import torch

from .dataset import parse_sop
from .model import EmbeddingNet, build_backbone, build_eval_transform
from .extract import embed_dataset
from .metrics import recall_at_k, map_at_r


def load_model(ckpt, device, zeroshot_backbone="resnet50"):
    if ckpt:
        state = torch.load(ckpt, map_location=device, weights_only=True)
        backbone = state.get("backbone", "resnet50")
        pooling = state.get("pooling", "avg")
        model = EmbeddingNet(backbone=backbone, emb_dim=state["emb_dim"],
                             pooling=pooling, pretrained=False)
        model.load_state_dict(state["model"])
        tag = f"{backbone} ({ckpt}, pooling={pooling})"
    else:
        model = build_backbone(zeroshot_backbone, pretrained=True)
        tag = f"Zero-shot {zeroshot_backbone} (без обучения)"
    return model.to(device).eval(), tag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/Stanford_Online_Products")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--backbone", default="resnet50")
    ap.add_argument("--split", default="test")
    args = ap.parse_args()
    device = "cuda"

    model, tag = load_model(args.ckpt, device, zeroshot_backbone=args.backbone)
    backbone = model.backbone if isinstance(model, EmbeddingNet) else model
    tf = build_eval_transform(backbone)

    paths, labels = parse_sop(args.root, args.split)
    emb, lab = embed_dataset(model, paths, labels, tf, device=device)
    print(f"Форма эмбеддингов={emb.shape}, классов={len(set(lab.tolist()))}")
    res = recall_at_k(emb, lab, ks=(1, 10, 100))
    mapr = map_at_r(emb, lab)
    print(f"=========== {tag} ===========")
    for k, v in res.items():
        print(f"{k}: {v*100:.2f}%")
    print(f"mAP@R: {mapr*100:.2f}%")


if __name__ == "__main__":
    main()




