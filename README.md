---
title: Visual Search E-commerce
colorFrom: orange
colorTo: red
sdk: gradio
sdk_version: 6.20.0
app_file: app.py
pinned: false
license: mit
---

# Visual Search для e-commerce

Поиск похожих товаров по фото (детекция YOLO + ConvNeXt-эмбеддинги + FAISS, калиброванная уверенность в каталоге), по тексту и гибрид фото + текст (CLIP).
Датасет: Stanford Online Products.

**Модель:** ConvNeXt-Small (backbone) + ArcFace-голова (metric learning) + вспомогательная классификационная голова (мультизадачное предсказание super-категории).
Метрики (тест SOP): R@1 84.86%, mAP@R 61.89%, OOD AUROC 97.44%, ECE 0.89%.



