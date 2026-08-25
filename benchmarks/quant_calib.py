"""
Диагностика причины развала эмбеддингов при static int8 квантизации ConvNeXt.

Гипотеза: к разрушению приводит не квантизация весов 
(dynamic-вариант сохраняет cos 0.95), а квантизация активаций - после 
LayerNorm/GELU у ConvNeXt широкий динамический диапазон с выбросами,
и калибровка по min/max тратит шкалу uint8 на хвосты.

Заменяю одну переменную за прогон - либо метод калибровки либо размер
калибровочного набора. Каждый метод запускаю отдельным процессом:
гистограммные калибраторы ORT накапливают все промежуточные активации
в памяти (HistogramCalibrater.intermediate_outputs), и на 200 фото это
приводило к OOM.

Запуск:
    python -m benchmarks.quant_calib --method minmax --calib-n 200
    python -m benchmarks.quant_calib --method minmax --calib-n 200 --exclude-idx 173
    python -m benchmarks.quant_calib --report
"""
import argparse
import csv
import logging
import os
import resource
import time
from pathlib import Path

import numpy as np
import torch
import onnxruntime as ort
from onnxruntime.quantization import (
    quantize_static, CalibrationDataReader, CalibrationMethod, QuantType, QuantFormat)
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image

from src.eval import load_model
from src.model import build_eval_transform

# Предупреждения про rank-1 веса LayerNorm уже изучены, здесь они мешают читать вывод
logging.getLogger().setLevel(logging.ERROR)

CKPT = "ckpt_convnext_small_avg_mtl1.0.pth"
BASE = "convnext_embed.onnx"
PREP = "convnext_embed_prep.onnx"
RESULTS = Path("benchmarks/quant_calib_results.csv")

# Фиксирую оценочный набор: если брать его относительно n_calib, то при
# сравнении разных размеров калибровки незаметно меняются сразу две переменные
N_EVAL = 200
EVAL_START = 1000

# Метод калибровки -> (CalibrationMethod, extra_options)
# Entropy оставила для воспроизводимости: в этой версии onnxruntime
# он даёт артефакт, который идентичен MinMax (проверено по md5)
METHODS = {
    "minmax": (CalibrationMethod.MinMax, {}),
    "percentile999": (CalibrationMethod.Percentile, {"CalibPercentile": 99.999}),
    "percentile99": (CalibrationMethod.Percentile, {"CalibPercentile": 99.9}),
    "percentile99_0": (CalibrationMethod.Percentile, {"CalibPercentile": 99.0}),
    "entropy": (CalibrationMethod.Entropy, {}),
}


class ThumbReader(CalibrationDataReader):
    def __init__(self, data):
        self.data = data
        self.it = iter(data)

    def get_next(self):
        x = next(self.it, None)
        return None if x is None else {"image": x}

    def rewind(self):
        self.it = iter(self.data)


def peak_ram_gb():
    # ru_maxrss на Linux возвращает килобайты
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024 ** 2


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
        print("Результатов пока нет, сначала прогоните методы")
        return
    with RESULTS.open() as f:
        rows = list(csv.DictReader(f))
    print("\n======= Static int8: метод калибровки и размер калибровочного набора =======")
    print(f"{'Калибровка':<16}{'Калибр.фото':>12}{'Исключено':>11}{'Размер,МБ':>11}"
          f"{'Latency,мс':>12}{'cos mean':>10}{'cos min':>9}{'Пик RAM,ГБ':>12}")
    for r in rows:
        print(f"{r['method']:<16}{r['n_calib']:>12}{r['excluded'] or '-':>11}"
              f"{float(r['size_mb']):>11.1f}{float(r['latency_ms']):>12.2f}"
              f"{float(r['cos_mean']):>10.4f}{float(r['cos_min']):>9.3f}"
              f"{float(r['peak_ram_gb']):>12.1f}")
    print("\nОриентиры: PyTorch fp32 = 157.08 мс, cos = 1.0;")
    print("ONNX fp32 = 165.76 мс, cos = 1.0; ONNX int8 dynamic = 227.91 мс, cos = 0.9508.")
    print("Для retrieval требуется cos > 0.99, иначе ранжирование соседей разрушается.")


def run(method_key, n_calib, exclude_idx):
    method, extra = METHODS[method_key]
    model, _ = load_model(CKPT, "cpu")
    model.eval()
    tf = build_eval_transform(model.backbone)

    thumbs = sorted(Path("demo_assets/thumbs").glob("*.jpg"))
    # Калибровочные и оценочные снимки не пересекаются, иначе модель 
    # калибруется под то, на чём я её измеряю
    calib_paths = [p for i, p in enumerate(thumbs[:n_calib]) if i not in exclude_idx]
    eval_paths = thumbs[EVAL_START:EVAL_START + N_EVAL]

    calib = [tf(Image.open(p).convert("RGB")).unsqueeze(0).numpy() for p in calib_paths]
    imgs = torch.stack([tf(Image.open(p).convert("RGB")) for p in eval_paths])
    with torch.no_grad():
        ref = model(imgs).numpy()
    del model

    if not Path(PREP).exists():
        quant_pre_process(BASE, PREP)

    excluded = ",".join(str(i) for i in sorted(exclude_idx))
    out = f"convnext_int8_{method_key}_n{n_calib}.onnx"
    print(f"Калибрую: {method_key}, {len(calib)} фото"
          f"{' (исключены: ' + excluded + ')' if excluded else ''} ...", flush=True)
    t0 = time.perf_counter()
    quantize_static(
        PREP, out, ThumbReader(calib),
        quant_format=QuantFormat.QDQ, per_channel=True,
        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
        calibrate_method=method, extra_options=extra,
    )
    calib_s = time.perf_counter() - t0

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(out, opts, providers=["CPUExecutionProvider"])
    lat = latency_ms(sess)

    o = sess.run(None, {"image": imgs.numpy()})[0]
    cos = (ref * o).sum(1) / (np.linalg.norm(ref, axis=1) * np.linalg.norm(o, axis=1))

    row = {
        "method": method_key,
        "n_calib": n_calib,
        "excluded": excluded,
        "size_mb": os.path.getsize(out) / 1024 ** 2,
        "latency_ms": lat,
        "cos_mean": cos.mean(),
        "cos_min": cos.min(),
        "calib_s": calib_s,
        "peak_ram_gb": peak_ram_gb(),
    }
    RESULTS.parent.mkdir(exist_ok=True)
    write_header = not RESULTS.exists()
    with RESULTS.open("a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(row))
        if write_header:
            w.writeheader()
        w.writerow(row)

    print(f"Готово: {method_key} n={n_calib} <- cos mean {row['cos_mean']:.4f}, "
          f"min {row['cos_min']:.3f}, latency {lat:.2f} мс, пик RAM {row['peak_ram_gb']:.1f} ГБ")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=list(METHODS))
    ap.add_argument("--calib-n", type=int, default=16)
    ap.add_argument("--exclude-idx", default="",
                    help="Индексы калибровочных снимков через запятую, которые надо исключить")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()

    if args.report:
        report()
    elif args.method:
        exclude = {int(x) for x in args.exclude_idx.split(",") if x.strip()}
        run(args.method, args.calib_n, exclude)
    else:
        ap.error("нужен либо --method, либо --report")


if __name__ == "__main__":
    main()
