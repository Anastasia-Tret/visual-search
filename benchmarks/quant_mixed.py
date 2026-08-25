"""
Проверка механизма интервенцией: оставляю проблемные узлы в fp32.

Наблюдение дало корреляцию:
- Максимум активаций всегда в residual-пути третьей стадии
(max/медиана до 1287x), 
- А шкала uint8 при диапазоне [0, 483] даёт шаг 1.89 при медиане 
тензора 0.897. 

Здесь проверяю причинность.

Что уже выяснилось:
- Из 144 Add-узлов только 36 относятся к остаточным соединениям (по одному на
  блок), остальные 108 - это bias у mlp.fc1/fc2 и Add внутри GELU;
- Из этих 36 ONNX Runtime в QDQ-режиме квантует лишь 4 (в третьей стадии - 1),
  поэтому исключение residual-сумм графа почти не меняет и на косинус не влияет.
  Квантизация активаций происходит на выходах Conv/MatMul, а не на суммах.

Режимы (лестница представлена "по цене"):
    baseline        - Как было, всё квантуется
    residual_deep   - residual-Add блоков 21-26 третьей стадии (6 узлов)
    residual_stage2 - residual-Add всей третьей стадии (27 узлов)
    residual_all    - residual-Add всех блоков сети (36 узлов)
    deep_all        - Все узлы блоков 21-26 третьей стадии, включая Conv/MatMul
    stage2_all      - Вся третья стадия в fp32 (верхняя граница эффекта)

Запуск:
    python -m benchmarks.quant_mixed --list-nodes
    python -m benchmarks.quant_mixed --mode deep_all --calib-n 200
    python -m benchmarks.quant_mixed --report
"""
import argparse
import csv
import logging
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
import onnx
import torch
import onnxruntime as ort
from onnxruntime.quantization import (
    quantize_static, CalibrationDataReader, CalibrationMethod, QuantType, QuantFormat)
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image

from src.eval import load_model
from src.model import build_eval_transform

logging.getLogger().setLevel(logging.ERROR)

CKPT = "ckpt_convnext_small_avg_mtl1.0.pth"
BASE = "convnext_embed.onnx"
PREP = "convnext_embed_prep.onnx"
RESULTS = Path("benchmarks/quant_mixed_results.csv")
N_EVAL = 200
EVAL_START = 1000
DEEP_FROM = 21

MODES = ["baseline", "residual_deep", "residual_stage2", "residual_all",
         "deep_all", "stage2_all"]


def residual_block_idx(name):
    """Номер блока, если узел - остаточное соединение блока, иначе None."""
    parts = name.split("/")
    if len(parts) < 2 or parts[-1] != "Add":
        return None
    seg = parts[-2]
    if not seg.startswith("blocks."):
        return None
    try:
        return int(seg.split(".")[1])
    except (IndexError, ValueError):
        return None


def any_block_idx(name):
    """Номер блока для любого узла внутри блока, не только для residual-Add."""
    for seg in name.split("/"):
        if seg.startswith("blocks."):
            try:
                return int(seg.split(".")[1])
            except (IndexError, ValueError):
                return None
    return None


def pick_nodes(graph, mode):
    """Отбираю узлы ONNX-графа, которые оставлю в fp32."""
    picked = []
    for n in graph.node:
        name = n.name or ""
        in_stage2 = "stages.2" in name
        res_idx = residual_block_idx(name)
        if mode == "residual_all" and res_idx is not None:
            picked.append(name)
        elif mode == "residual_stage2" and res_idx is not None and in_stage2:
            picked.append(name)
        elif mode == "residual_deep" and res_idx is not None and in_stage2 and res_idx >= DEEP_FROM:
            picked.append(name)
        elif mode == "deep_all" and in_stage2:
            bi = any_block_idx(name)
            if bi is not None and bi >= DEEP_FROM:
                picked.append(name)
        elif mode == "stage2_all" and in_stage2:
            picked.append(name)
    return picked


class ThumbReader(CalibrationDataReader):
    def __init__(self, data):
        self.data = data
        self.it = iter(data)

    def get_next(self):
        x = next(self.it, None)
        return None if x is None else {"image": x}

    def rewind(self):
        self.it = iter(self.data)


def latency_ms(sess, n=50):
    x = np.random.randn(1, 3, 224, 224).astype("float32")
    for _ in range(5):
        sess.run(None, {"image": x})
    t = time.perf_counter()
    for _ in range(n):
        sess.run(None, {"image": x})
    return (time.perf_counter() - t) / n * 1000


def report():
    if not RESULTS.exists():
        print("Результатов пока нет")
        return
    with RESULTS.open() as f:
        rows = list(csv.DictReader(f))
    print("\n======= Смешанная точность: какие узлы оставлены в fp32 =======")
    print(f"{'Режим':<18}{'Узлов в fp32':>14}{'Размер,МБ':>11}{'Latency,мс':>12}"
          f"{'Ускор.':>9}{'cos mean':>10}{'cos min':>9}")
    for r in rows:
        lat = float(r["latency_ms"])
        print(f"{r['mode']:<18}{r['excluded_nodes']:>14}{float(r['size_mb']):>11.1f}"
              f"{lat:>12.2f}{157.08 / lat:>8.2f}x{float(r['cos_mean']):>10.4f}"
              f"{float(r['cos_min']):>9.3f}")
    print("\nОриентиры: PyTorch fp32 = 157.08 мс, cos = 1.0.")
    print("Порог пригодности для retrieval - cos > 0.99.")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=MODES)
    ap.add_argument("--calib-n", type=int, default=200)
    ap.add_argument("--list-nodes", action="store_true")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()

    if not Path(PREP).exists():
        quant_pre_process(BASE, PREP)

    if args.report:
        report()
        return

    graph = onnx.load(PREP).graph

    if args.list_nodes:
        print("======= Состав ONNX-графа по типам узлов =======")
        for op, cnt in Counter(n.op_type for n in graph.node).most_common(10):
            print(f"{op:>20}: {cnt}")
        print("\n======= Сколько узлов отбирает каждое правило =======")
        for mode in MODES[1:]:
            print(f"{mode:>16}: {len(pick_nodes(graph, mode))}")
        return

    if not args.mode:
        ap.error("нужен --mode, --list-nodes или --report")

    exclude = [] if args.mode == "baseline" else pick_nodes(graph, args.mode)
    print(f"Режим {args.mode}: оставляю в fp32 узлов - {len(exclude)}")
    if args.mode != "baseline" and not exclude:
        print("Важно: правило не отобрало ни одного узла, проверьте --list-nodes")
        return

    model, _ = load_model(CKPT, "cpu")
    model.eval()
    tf = build_eval_transform(model.backbone)
    thumbs = sorted(Path("demo_assets/thumbs").glob("*.jpg"))
    calib = [tf(Image.open(p).convert("RGB")).unsqueeze(0).numpy()
             for p in thumbs[:args.calib_n]]
    imgs = torch.stack([tf(Image.open(p).convert("RGB"))
                        for p in thumbs[EVAL_START:EVAL_START + N_EVAL]])
    with torch.no_grad():
        ref = model(imgs).numpy()
    del model

    out = f"convnext_int8_mixed_{args.mode}.onnx"
    t0 = time.perf_counter()
    quantize_static(
        PREP, out, ThumbReader(calib),
        quant_format=QuantFormat.QDQ, per_channel=True,
        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
        calibrate_method=CalibrationMethod.MinMax,
        nodes_to_exclude=exclude,
    )
    calib_s = time.perf_counter() - t0

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(out, opts, providers=["CPUExecutionProvider"])
    lat = latency_ms(sess)
    o = sess.run(None, {"image": imgs.numpy()})[0]
    cos = (ref * o).sum(1) / (np.linalg.norm(ref, axis=1) * np.linalg.norm(o, axis=1))

    row = {
        "mode": args.mode,
        "excluded_nodes": len(exclude),
        "n_calib": args.calib_n,
        "size_mb": os.path.getsize(out) / 1024 ** 2,
        "latency_ms": lat,
        "cos_mean": float(cos.mean()),
        "cos_min": float(cos.min()),
        "calib_s": calib_s,
    }
    write_header = not RESULTS.exists()
    with RESULTS.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if write_header:
            w.writeheader()
        w.writerow(row)

    print(f"{args.mode}: cos mean {row['cos_mean']:.4f}, min {row['cos_min']:.3f}, "
          f"latency {lat:.2f} мс, размер {row['size_mb']:.1f} МБ")


if __name__ == "__main__":
    main()
