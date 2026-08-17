import os
import time
import torch
from src.eval import load_model

model, _ = load_model("ckpt_convnext_small_avg_mtl1.0.pth", "cpu")
model.eval()
print(f"Ядер CPU: {os.cpu_count()} | потоков torch: {torch.get_num_threads()}")

x = torch.randn(1, 3, 224, 224)
with torch.no_grad():
    for _ in range(5):
        model(x)
    t = time.perf_counter()
    for _ in range(50):
        model(x)
lat = (time.perf_counter() - t) / 50 * 1000
print(f"PyTorch fp32, многопоточно: {lat:.1f} мс/изображение")




