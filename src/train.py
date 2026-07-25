import argparse
import random
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import parse_sop, make_train_val_split, ImageDataset
from .model import EmbeddingNet, get_normalization, build_train_transform, build_eval_transform
from .losses import BatchHardTripletLoss
from .samplers import PKSampler
from .extract import embed_dataset
from .metrics import recall_at_k


def set_seed(s=42):
    random.seed(s); np.random.seed(s)
    torch.manual_seed(s); torch.cuda.manual_seed_all(s)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/Stanford_Online_Products")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--iters", type=int, default=1000)   # Итераций (батчей) на эпоху
    ap.add_argument("--p", type=int, default=32)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--margin", type=float, default=0.2)
    ap.add_argument("--emb-dim", type=int, default=512)
    ap.add_argument("--out", default="best.pth")
    args = ap.parse_args()
    set_seed(42)
    device = "cuda"

    paths, labels = parse_sop(args.root, "train")
    (tr_p, tr_l), (va_p, va_l) = make_train_val_split(paths, labels, n_val_classes=1000)
    print(f"train: {len(tr_p)} фото / {len(set(tr_l))} классов | "
          f"val: {len(va_p)} фото / {len(set(va_l))} классов")

    model = EmbeddingNet(emb_dim=args.emb_dim).to(device)
    mean, std, size = get_normalization(model.backbone)
    train_tf = build_train_transform(mean, std, size)
    eval_tf = build_eval_transform(model.backbone)

    train_dl = DataLoader(
        ImageDataset(tr_p, tr_l, train_tf),
        batch_size=args.p * args.k,
        sampler=PKSampler(tr_l, p=args.p, k=args.k, num_batches=args.iters),
        num_workers=8, pin_memory=True, drop_last=True,
    )

    criterion = BatchHardTripletLoss(margin=args.margin)
    # Backbone дообучаю мягко, голову-проекцию — быстрее
    optim = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": 1e-5},
        {"params": model.proj.parameters(), "lr": 1e-4},
    ], weight_decay=1e-4)
    scaler = torch.amp.GradScaler("cuda")

    best_r1 = 0.0
    for epoch in range(1, args.epochs + 1):
        model.train()
        running = 0.0
        for x, y in tqdm(train_dl, desc=f"Эпоха {epoch}/{args.epochs}"):
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            optim.zero_grad()
            with torch.autocast(device_type="cuda"):
                emb = model(x)
            loss = criterion(emb.float(), y)   # loss в fp32 для устойчивости
            scaler.scale(loss).backward()
            scaler.step(optim)
            scaler.update()
            running += loss.item()

        # Валидация на held-out классах: по ней выбираю лучший чекпойнт
        va_emb, va_lab = embed_dataset(model, va_p, va_l, eval_tf, device=device)
        res = recall_at_k(va_emb, va_lab, ks=(1, 10))
        print(f"[эпоха {epoch}] loss={running/len(train_dl):.4f}  "
              f"val R@1={res['R@1']*100:.2f}%  R@10={res['R@10']*100:.2f}%")
        if res["R@1"] > best_r1:
            best_r1 = res["R@1"]
            torch.save({"model": model.state_dict(), "emb_dim": args.emb_dim}, args.out)
            print(f"  -> сохранила лучший чекпойнт: val R@1={best_r1*100:.2f}%")

    print(f"=========== Готово. Лучший val R@1={best_r1*100:.2f}% -> {args.out} ===========")


if __name__ == "__main__":
    main()



