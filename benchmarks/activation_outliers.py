"""
Послойное измерение выбросов активаций (без квантизации).

Что показывает:
1. Топ слоёв по абсолютной величине активаций с внутритензорной статистикой,
   усреднённой по нескольким снимкам. 
   Если max на порядки больше медианы, шкала uint8 расходуется на единицы 
   каналов, а "полезный" сигнал схлопывается: 256 уровней на диапазон [0, 483] 
   дают шаг 1.89, и всё, что меньше, округляется до нуля.
2. Тензоры, чей диапазон расширяется при добавлении снимков после --split
   (именно там static int8 обваливается с cos 0.61 до 0.22).

Статистику внутри тензора усредняю по --inner-n снимкам и привожу разброс:
число max/медиана идёт в README.

Запуск:
    python -m benchmarks.activation_outliers --n 200 --split 180 --inner-n 20
"""
import argparse
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from src.eval import load_model
from src.model import build_eval_transform

CKPT = "ckpt_convnext_small_avg_mtl1.0.pth"
OUT_NPY = Path("benchmarks/activation_per_layer.npy")


def leaf_modules(model):
    return [(n, m) for n, m in model.named_modules() if not list(m.children())]


def collect_max(model, tf, paths, leaves):
    """Проход 1: Максимум |активации| по каждому слою на каждом снимке."""
    names = [n for n, _ in leaves]
    current = {}

    def make_hook(name):
        def hook(_module, _inp, out):
            if isinstance(out, torch.Tensor) and out.is_floating_point():
                current[name] = out.detach()
        return hook

    handles = [m.register_forward_hook(make_hook(n)) for n, m in leaves]
    acts = np.zeros((len(paths), len(names)), dtype=np.float32)
    with torch.no_grad():
        for i, p in enumerate(paths):
            current.clear()
            model(tf(Image.open(p).convert("RGB")).unsqueeze(0))
            for j, name in enumerate(names):
                t = current.get(name)
                if t is not None:
                    acts[i, j] = t.abs().max().item()
    for h in handles:
        h.remove()
    return acts, names


def collect_inner(model, tf, paths, leaves, targets):
    """Проход 2: Медиана / p99 / max внутри тензора, по каждому снимку отдельно."""
    target_set = set(targets)
    stats = {n: [] for n in targets}

    def make_hook(name):
        def hook(_module, _inp, out):
            if isinstance(out, torch.Tensor) and out.is_floating_point():
                flat = out.detach().abs().flatten().float()
                stats[name].append((flat.median().item(),
                                    torch.quantile(flat, 0.99).item(),
                                    flat.max().item()))
        return hook

    handles = [m.register_forward_hook(make_hook(n))
               for n, m in leaves if n in target_set]
    with torch.no_grad():
        for p in paths:
            model(tf(Image.open(p).convert("RGB")).unsqueeze(0))
    for h in handles:
        h.remove()
    return stats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--split", type=int, default=180,
                    help="Граница, после которой калибровка обваливается")
    ap.add_argument("--inner-n", type=int, default=20,
                    help="По скольким снимкам усреднять внутритензорную статистику")
    ap.add_argument("--top", type=int, default=8)
    args = ap.parse_args()

    model, _ = load_model(CKPT, "cpu")
    model.eval()
    tf = build_eval_transform(model.backbone)
    thumbs = sorted(Path("demo_assets/thumbs").glob("*.jpg"))[:args.n]
    leaves = leaf_modules(model)
    print(f"Листовых модулей: {len(leaves)}")

    acts, names = collect_max(model, tf, thumbs, leaves)
    np.save(OUT_NPY, acts)

    per_layer_max = acts.max(axis=0)
    order = np.argsort(-per_layer_max)[:args.top]
    targets = [names[j] for j in order]

    print(f"Собираю внутритензорную статистику по {args.inner_n} снимкам ...")
    inner = collect_inner(model, tf, thumbs[:args.inner_n], leaves, targets)

    print(f"\n======= Топ-{args.top} слоёв: внутритензорная статистика "
          f"(среднее ± std по {args.inner_n} снимкам) =======")
    print(f"{'max по набору':>14}{'медиана':>18}{'p99':>18}{'max/медиана':>20}  слой")
    for j in order:
        name = names[j]
        arr = np.array(inner[name])
        med, p99, mx = arr[:, 0], arr[:, 1], arr[:, 2]
        ratio = mx / np.maximum(med, 1e-12)
        print(f"{per_layer_max[j]:>14.1f}"
              f"{med.mean():>11.3f} ± {med.std():<5.3f}"
              f"{p99.mean():>11.2f} ± {p99.std():<5.2f}"
              f"{ratio.mean():>12.0f}x ± {ratio.std():<5.0f}  {name}")

    head_max = acts[:args.split].max(axis=0)
    full_max = acts.max(axis=0)
    growth = np.where(head_max > 0, full_max / np.maximum(head_max, 1e-9), 0)

    print(f"\n======= Слои, чей диапазон расширили снимки {args.split}-{args.n} =======")
    print(f"{'max[0:' + str(args.split) + ']':>14}{'max[0:' + str(args.n) + ']':>14}{'рост':>10}  слой")
    shown = 0
    for j in np.argsort(-growth):
        if growth[j] <= 1.0001 or shown >= args.top:
            continue
        print(f"{head_max[j]:>14.2f}{full_max[j]:>14.2f}{growth[j]:>9.2f}x  {names[j]}")
        shown += 1
    if shown == 0:
        print("Ни один слой не расширил диапазон")

    top_max = per_layer_max[order[0]]
    print(f"\nШаг шкалы uint8 для самого крупного тензора: {top_max / 255:.2f}")
    print(f"Разброс максимумов между снимками: "
          f"{acts.max(axis=1).max() / np.median(acts.max(axis=1)):.1f}x")
    print(f"Матрица [снимки x слои] сохранена в {OUT_NPY}")


if __name__ == "__main__":
    main()
