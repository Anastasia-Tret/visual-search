import numpy as np
import torch
import onnxruntime as ort

from src.eval import load_model

model, tag = load_model("ckpt_convnext_small_avg_mtl1.0.pth", "cpu")
model.eval()

dummy = torch.randn(1, 3, 224, 224)
torch.onnx.export(
    model, dummy, "convnext_embed.onnx",
    input_names=["image"], output_names=["embedding"],
    dynamic_axes={"image": {0: "batch"}, "embedding": {0: "batch"}},
    opset_version=17,
)
print("Экспорт convnext_embed.onnx успешно завершён")

# Проверка корректности: эмбеддинги PyTorch vs ONNX (должны совпадать)
x = torch.randn(4, 3, 224, 224)
with torch.no_grad():
    pt = model(x).numpy()
sess = ort.InferenceSession("convnext_embed.onnx", providers=["CPUExecutionProvider"])
onx = sess.run(None, {"image": x.numpy()})[0]
cos = (pt * onx).sum(1) / (np.linalg.norm(pt, axis=1) * np.linalg.norm(onx, axis=1))
print(f"Косинус PyTorch vs ONNX (по 4 примерам): {np.round(cos, 5)}")
print(f"Средний косинус: {cos.mean():.6f}  (ожидается ~1.0)")




