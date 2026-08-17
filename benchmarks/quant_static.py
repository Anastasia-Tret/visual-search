import os
import time
from pathlib import Path
import numpy as np
import torch
import onnxruntime as ort
from onnxruntime.quantization import (
    quantize_static, CalibrationDataReader, QuantType, QuantFormat)
from onnxruntime.quantization.shape_inference import quant_pre_process
from PIL import Image

from src.eval import load_model
from src.model import build_eval_transform

torch.set_num_threads(1)

model, _ = load_model("ckpt_convnext_small_avg_mtl1.0.pth", "cpu")
model.eval()
tf = build_eval_transform(model.backbone)
thumbs = sorted(Path("demo_assets/thumbs").glob("*.jpg"))[:200]
calib = [tf(Image.open(p).convert("RGB")).unsqueeze(0).numpy() for p in thumbs]


class ThumbReader(CalibrationDataReader):
    def __init__(self, data):
        self.data = data
        self.it = iter(data)
    def get_next(self):
        x = next(self.it, None)
        return None if x is None else {"image": x}
    def rewind(self):
        self.it = iter(self.data)


# Оптимизационный препроцесс + static-квантизация (QDQ, per-channel)
quant_pre_process("convnext_embed.onnx", "convnext_embed_prep.onnx")
quantize_static(
    "convnext_embed_prep.onnx", "convnext_embed_int8_static.onnx",
    ThumbReader(calib),
    quant_format=QuantFormat.QDQ, per_channel=True,
    activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
)
print("static int8 модель: convnext_embed_int8_static.onnx")

opts = ort.SessionOptions(); opts.intra_op_num_threads = 1
sess32 = ort.InferenceSession("convnext_embed.onnx", opts, providers=["CPUExecutionProvider"])
sess8d = ort.InferenceSession("convnext_embed_int8.onnx", opts, providers=["CPUExecutionProvider"])
sess8s = ort.InferenceSession("convnext_embed_int8_static.onnx", opts, providers=["CPUExecutionProvider"])

mb = lambda p: os.path.getsize(p) / 1024 ** 2


def lat_pt(n=50):
    x = torch.randn(1, 3, 224, 224)
    with torch.no_grad():
        for _ in range(5): model(x)
        t = time.perf_counter()
        for _ in range(n): model(x)
    return (time.perf_counter() - t) / n * 1000


def lat_onnx(sess, n=50):
    x = np.random.randn(1, 3, 224, 224).astype("float32")
    for _ in range(5): sess.run(None, {"image": x})
    t = time.perf_counter()
    for _ in range(n): sess.run(None, {"image": x})
    return (time.perf_counter() - t) / n * 1000


imgs = torch.stack([tf(Image.open(p).convert("RGB")) for p in thumbs])
with torch.no_grad():
    pt = model(imgs).numpy()


def cos(sess):
    o = sess.run(None, {"image": imgs.numpy()})[0]
    c = (pt * o).sum(1) / (np.linalg.norm(pt, axis=1) * np.linalg.norm(o, axis=1))
    return c.mean(), c.min()


l_pt, l32, l8d, l8s = lat_pt(), lat_onnx(sess32), lat_onnx(sess8d), lat_onnx(sess8s)
cd, cs = cos(sess8d), cos(sess8s)

print("\n=========== dynamic vs static int8 (CPU, 1 поток) ===========")
print(f"{'Вариант':<20}{'Размер,МБ':>11}{'Latency,мс':>12}{'Ускор.':>9}{'cos mean/min':>18}")
print(f"{'PyTorch fp32':<20}{mb('ckpt_convnext_small_avg_mtl1.0.pth'):>11.1f}{l_pt:>12.2f}{'1.00x':>9}{'—':>18}")
print(f"{'ONNX fp32':<20}{mb('convnext_embed.onnx'):>11.1f}{l32:>12.2f}{f'{l_pt/l32:.2f}x':>9}{'1.00000':>18}")
print(f"{'ONNX int8 dynamic':<20}{mb('convnext_embed_int8.onnx'):>11.1f}{l8d:>12.2f}{f'{l_pt/l8d:.2f}x':>9}{f'{cd[0]:.4f}/{cd[1]:.3f}':>18}")
print(f"{'ONNX int8 static':<20}{mb('convnext_embed_int8_static.onnx'):>11.1f}{l8s:>12.2f}{f'{l_pt/l8s:.2f}x':>9}{f'{cs[0]:.4f}/{cs[1]:.3f}':>18}") 




