import os
import time
from pathlib import Path
import numpy as np
import torch
import onnxruntime as ort
from onnxruntime.quantization import quantize_dynamic, QuantType
from PIL import Image

from src.eval import load_model
from src.model import build_eval_transform

torch.set_num_threads(1)   # Однопоточный замер latency

quantize_dynamic("convnext_embed.onnx", "convnext_embed_int8.onnx",
                 weight_type=QuantType.QInt8)
print("int8-модель создана: convnext_embed_int8.onnx")

model, _ = load_model("ckpt_convnext_small_avg_mtl1.0.pth", "cpu")
model.eval()
opts = ort.SessionOptions()
opts.intra_op_num_threads = 1
sess32 = ort.InferenceSession("convnext_embed.onnx", opts, providers=["CPUExecutionProvider"])
sess8 = ort.InferenceSession("convnext_embed_int8.onnx", opts, providers=["CPUExecutionProvider"])

mb = lambda p: os.path.getsize(p) / 1024 ** 2


def lat_pt(n=50):
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        for _ in range(5):
            model(x)
        t = time.perf_counter()
        for _ in range(n):
            model(x)
    return (time.perf_counter() - t) / n * 1000


def lat_onnx(sess, n=50):
    x = np.random.randn(1, 3, 224, 224).astype("float32")
    for _ in range(5):
        sess.run(None, {"image": x})
    t = time.perf_counter()
    for _ in range(n):
        sess.run(None, {"image": x})
    return (time.perf_counter() - t) / n * 1000


l_pt, l_32, l_8 = lat_pt(), lat_onnx(sess32), lat_onnx(sess8)

# Косинус PyTorch vs int8 на реальных фото галереи
tf = build_eval_transform(model.backbone)
thumbs = sorted(Path("demo_assets/thumbs").glob("*.jpg"))[:200]
imgs = torch.stack([tf(Image.open(p).convert("RGB")) for p in thumbs])
with torch.no_grad():
    pt = model(imgs).numpy()
o8 = sess8.run(None, {"image": imgs.numpy()})[0]
cos = (pt * o8).sum(1) / (np.linalg.norm(pt, axis=1) * np.linalg.norm(o8, axis=1))

print("\n=========== Оптимизация инференса (CPU, 1 поток) ===========")
print(f"{'Вариант':<16}{'Размер, МБ':>12}{'Latency, мс':>13}{'Ускорение':>12}")
print(f"{'PyTorch fp32':<16}{mb('ckpt_convnext_small_avg_mtl1.0.pth'):>12.1f}{l_pt:>13.2f}{'1.00x':>12}")
print(f"{'ONNX fp32':<16}{mb('convnext_embed.onnx'):>12.1f}{l_32:>13.2f}{l_pt / l_32:>11.2f}x")
print(f"{'ONNX int8':<16}{mb('convnext_embed_int8.onnx'):>12.1f}{l_8:>13.2f}{l_pt / l_8:>11.2f}x")
print(f"\nКачество int8 (реальные фото): средний косинус vs fp32 = {cos.mean():.5f}, min = {cos.min():.5f}")





