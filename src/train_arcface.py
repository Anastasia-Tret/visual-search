import argparse
import math
import random
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import parse_sop, make_train_val_split, ImageDataset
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
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--emb-dim", type=int, default=512)
    ap.add_argument("--s", type=float, default=30.0)
    ap.add_argument("--m", type=float, default=0.5)
    ap.add_argument("--lr-backbone", type=float, default=1e-4)
    ap.add_argument("--lr-head", type=float, default=1e-3)
    ap.add_argument("--warmup-epochs", type=float, default=1.0)
    ap.add_argument("--out", default="best_arcface_v2.pth")
    args = ap.parse_args()
    set_seed(42)
    device = "cuda"

    paths, labels = parse_sop(args.root, "train")
    (tr_p, tr_l), (va_p, va_l) = make_train_val_split(paths, labels, n_val_classes=1000)
    # Ремап меток train -> непрерывные 0..C-1 (нужно для классификации ArcFace)
    classes = sorted(set(tr_l))
    class_to_idx = {c: i for i, c in enumerate(classes)}
    tr_y = [class_to_idx[c] for c in tr_l]
    num_classes = len(classes)
    print(f"train: {len(tr_p)} фото / {num_classes} классов | "
          f"val: {len(va_p)} фото / {len(set(va_l))} классов")

    model = EmbeddingNet(emb_dim=args.emb_dim, pooling="gem").to(device)
    head = ArcFace(args.emb_dim, num_classes, s=args.s, m=args.m).to(device)
    mean, std, size = get_normalization(model.backbone)
    train_tf = build_train_transform(mean, std, size)
    eval_tf = build_eval_transform(model.backbone)

    train_dl = DataLoader(ImageDataset(tr_p, tr_y, train_tf), batch_size=args.batch_size,
                          shuffle=True, num_workers=8, pin_memory=True, drop_last=True)

    criterion = nn.CrossEntropyLoss()
    optim = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": args.lr_backbone},
        {"params": model.proj.parameters(), "lr": args.lr_head},
        {"params": model.pool.parameters(), "lr": args.lr_head},
        {"params": head.parameters(), "lr": args.lr_head},
    ], weight_decay=1e-4)

    steps_per_epoch = len(train_dl)
    total_steps = args.epochs * steps_per_epoch
    warmup_steps = max(1, int(args.warmup_epochs * steps_per_epoch))

    def lr_lambda(step):
        # Линейный прогрев <- защищаю предобученный backbone от больших
        # Градиентов случайно инициализированной ArcFace-головы
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        progress = (step - warmup_steps) / max(1, total_steps - warmup_steps)
        return 0.5 * (1.0 + math.cos(math.pi * progress))  # Косинусный отжиг

    sched = torch.optim.lr_scheduler.LambdaLR(optim, lr_lambda)
    scaler = torch.amp.GradScaler("cuda")

    best_r1 = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train(); head.train()
        running = 0.0
        for x, y in tqdm(train_dl, desc=f"Эпоха {epoch}/{args.epochs}"):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optim.zero_grad()
            with torch.autocast(device_type="cuda"):
                emb = model(x)
            logits = head(emb.float(), y)      # Голову считаю в fp32 (устойчивый arccos)
            loss = criterion(logits, y)
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
            sched.step()                        # Шаг расписания на КАЖДОЙ итерации
            running += loss.item()

        # Валидация по эмбеддингам (голова ArcFace на инференсе не нужна)
        va_emb, va_lab = embed_dataset(model, va_p, va_l, eval_tf, device=device)
        res = recall_at_k(va_emb, va_lab, ks=(1, 10))
        cur_lr = optim.param_groups[0]["lr"]
        print(f"[эпоха {epoch}] loss={running/len(train_dl):.4f}  lr_bb={cur_lr:.2e}  "
              f"val R@1={res['R@1']*100:.2f}%  R@10={res['R@10']*100:.2f}%")
        if res["R@1"] > best_r1:
            best_r1 = res["R@1"]
            torch.save({"model": model.state_dict(), "emb_dim": args.emb_dim,
                        "pooling": "gem"}, args.out)
            print(f"  -> сохранила лучший чекпойнт: val R@1={best_r1*100:.2f}%")

    print(f"=========== Готово. Лучший val R@1={best_r1*100:.2f}% -> {args.out} ===========")


if __name__ == "__main__":
    main()




