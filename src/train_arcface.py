import argparse
import math
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import parse_sop, make_train_val_split, ImageDataset, category_of
from .model import (EmbeddingNet, ArcFace, get_normalization,
                    build_train_transform, build_eval_transform)
from .extract import embed_dataset
from .metrics import recall_at_k


def set_seed(s=42):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/Stanford_Online_Products")
    ap.add_argument("--backbone", default="resnet50")
    ap.add_argument("--pooling", default="avg", choices=["avg", "gem"])
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--emb-dim", type=int, default=512)
    ap.add_argument("--s", type=float, default=30.0)
    ap.add_argument("--m", type=float, default=0.5)
    ap.add_argument("--lr-backbone", type=float, default=1e-4)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--warmup-epochs", type=float, default=1.0)
    ap.add_argument("--cat-weight", type=float, default=0.0,
                    help="Вес мультизадачной категорийной CE (0 = выключено)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.out is None:
        suffix = f"_mtl{args.cat_weight}" if args.cat_weight > 0 else ""
        args.out = f"ckpt_{args.backbone}_{args.pooling}{suffix}_s{args.seed}.pth"
    set_seed(args.seed)
    device = "cuda"

    paths, labels = parse_sop(args.root, "train")
    (tr_p, tr_l), (va_p, va_l) = make_train_val_split(paths, labels, n_val_classes=1000)
    classes = sorted(set(tr_l))
    class_to_idx = {c: i for i, c in enumerate(classes)}
    tr_y = [class_to_idx[c] for c in tr_l]
    num_classes = len(classes)

    cat_head = None
    tr_c = None
    cat_criterion = None
    if args.cat_weight > 0:
        cat_names = sorted({category_of(p) for p in tr_p})
        cat_to_idx = {c: i for i, c in enumerate(cat_names)}
        tr_c = [cat_to_idx[category_of(p)] for p in tr_p]
        cat_head = nn.Linear(args.emb_dim, len(cat_names)).to(device)
        cat_criterion = nn.CrossEntropyLoss()
        print(f"multi-task: {len(cat_names)} категорий {cat_names}, cat_weight={args.cat_weight}")

    print(f"backbone={args.backbone} pooling={args.pooling} -> {args.out}")
    print(f"train: {len(tr_p)} фото / {num_classes} классов | "
          f"val: {len(va_p)} фото / {len(set(va_l))} классов")

    model = EmbeddingNet(backbone=args.backbone, emb_dim=args.emb_dim,
                         pooling=args.pooling, pretrained=True).to(device)
    head = ArcFace(args.emb_dim, num_classes, s=args.s, m=args.m).to(device)
    mean, std, size = get_normalization(model.backbone)
    train_tf = build_train_transform(mean, std, size)
    eval_tf = build_eval_transform(model.backbone)

    train_dl = DataLoader(ImageDataset(tr_p, tr_y, train_tf, labels2=tr_c),
                          batch_size=args.batch_size, shuffle=True,
                          num_workers=8, pin_memory=True, drop_last=True)

    criterion = nn.CrossEntropyLoss()
    param_groups = [
        {"params": model.backbone.parameters(), "lr": args.lr_backbone},
        {"params": model.proj.parameters(), "lr": args.lr_head},
        {"params": head.parameters(), "lr": args.lr_head},
    ]
    if model.pool is not None:
        param_groups.append({"params": model.pool.parameters(), "lr": args.lr_head})
    if cat_head is not None:
        param_groups.append({"params": cat_head.parameters(), "lr": args.lr_head})
    optim = torch.optim.AdamW(param_groups, weight_decay=1e-4)

    steps_per_epoch = len(train_dl)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = max(1, int(args.warmup_epochs * steps_per_epoch))

    def lr_lambda(step):
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    sched = torch.optim.lr_scheduler.LambdaLR(optim, lr_lambda)
    scaler = torch.amp.GradScaler("cuda")

    best_r1 = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train(); head.train()
        if cat_head is not None:
            cat_head.train()
        running = 0.0
        for batch in tqdm(train_dl, desc=f"Эпоха {epoch}/{args.epochs}"):
            if cat_head is not None:
                x, y, yc = batch
                yc = yc.to(device, non_blocking=True)
            else:
                x, y = batch
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optim.zero_grad()
            with torch.autocast(device_type="cuda"):
                emb = model(x)
            emb_f = emb.float()
            loss = criterion(head(emb_f, y), y)
            if cat_head is not None:
                loss = loss + args.cat_weight * cat_criterion(cat_head(emb_f), yc)
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
            sched.step()
            running += loss.item()

        va_emb, va_lab = embed_dataset(model, va_p, va_l, eval_tf, device=device)
        res = recall_at_k(va_emb, va_lab, ks=(1, 10))
        print(f"[эпоха {epoch}] loss={running/len(train_dl):.4f}  "
              f"lr_bb={optim.param_groups[0]['lr']:.2e}  "
              f"val R@1={res['R@1']*100:.2f}%  R@10={res['R@10']*100:.2f}%")
        if res["R@1"] > best_r1:
            best_r1 = res["R@1"]
            torch.save({"model": model.state_dict(), "emb_dim": args.emb_dim,
                        "pooling": args.pooling, "backbone": args.backbone}, args.out)
            print(f"  -> сохранила лучший чекпойнт: val R@1={best_r1*100:.2f}%")

    print(f"=========== Готово [{args.backbone}, cat_weight={args.cat_weight}]. "
          f"Лучший val R@1={best_r1*100:.2f}% -> {args.out} ===========")


if __name__ == "__main__":
    main()





