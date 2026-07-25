import torch, timm, faiss, numpy as np

print("=========== ПРОВЕРКА ОКРУЖЕНИЯ ===========")
print(f"torch:        {torch.__version__}")
print(f"CUDA доступна: {torch.cuda.is_available()}")
assert torch.cuda.is_available(), "CUDA не видна — нужна проверка nvidia-smi в WSL"
print(f"GPU:          {torch.cuda.get_device_name(0)}")
print(f"compute cap:  {torch.cuda.get_device_capability(0)}")  # Ожидание (8, 9) для Ada
print(f"timm:         {timm.__version__}")
print(f"faiss:        есть, ncpu={faiss.omp_get_max_threads()}")

# Реальная операция на GPU + backbone-прогон — проверка, что не только импорт работает
x = torch.randn(2, 3, 224, 224, device="cuda")
m = timm.create_model("resnet50", pretrained=True, num_classes=0).cuda().eval()
with torch.no_grad():
    y = m(x)
print(f"resnet50 фичи: {tuple(y.shape)}  (ждём (2, 2048))")

# FAISS-санити: поиск на игрушечных векторах
d = 8
idx = faiss.IndexFlatIP(d)
v = np.random.rand(5, d).astype("float32"); faiss.normalize_L2(v)
idx.add(v); sims, ids = idx.search(v, 2)
print(f"faiss поиск ok: топ-1 для каждого = сам себя? {(ids[:,0]==np.arange(5)).all()}")
print("=========== ВСЁ ОК ===========")



