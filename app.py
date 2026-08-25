import json
import math
import os
from collections import Counter
from pathlib import Path
import numpy as np
import torch
import faiss
import gradio as gr
import open_clip
from PIL import Image

Image.MAX_IMAGE_PIXELS = 50_000_000
MAX_SIDE = 1024

from src.search import VisualSearch
from src.detect import detect_objects, draw_boxes, crop

ASSETS = Path("demo_assets")
CKPT = "ckpt_convnext_small_avg_mtl1.0.pth"
CLIP_MODEL = "ViT-B-32"
CLIP_PRETRAINED = "laion2b_s34b_b79k"
TOPK = 12
THUMBS_DIR = str((ASSETS / "thumbs").resolve())

CAT_RU = {
    "bicycle": "велосипеды", "cabinet": "шкафы", "chair": "стулья",
    "coffee_maker": "кофеварки", "fan": "вентиляторы", "kettle": "чайники",
    "lamp": "лампы", "mug": "кружки", "sofa": "диваны", "stapler": "степлеры",
    "table": "столы", "toaster": "тостеры",
}

# ---- Визуальный поиск (ArcFace + калибровка) ----
VS = VisualSearch(CKPT, assets=str(ASSETS), device="cpu")
THUMBS, CATS = VS.thumbs, VS.cats

# ---- CLIP: текст/гибрид ----
GAL_CLIP = np.load(ASSETS / "gallery_clip.npy").astype("float32")
clip_model, _, clip_preprocess = open_clip.create_model_and_transforms(
    CLIP_MODEL, pretrained=CLIP_PRETRAINED)
clip_model.eval()
clip_tokenizer = open_clip.get_tokenizer(CLIP_MODEL)


def _prep(img):
    img = img.convert("RGB")
    if max(img.size) > MAX_SIDE:
        img.thumbnail((MAX_SIDE, MAX_SIDE))
    return img


def _norm(v):
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _status_visual(p_in, cat, frac):
    # SEC: в вывод только числа и имена категорий из фикс-словаря, не текст юзера
    name = CAT_RU.get(cat, cat)
    if p_in >= 0.5:
        head = (f"В каталоге есть похожее — категория «{name}»" if frac >= 0.5
                else "В каталоге есть похожее (категория неоднозначна)")
        return f"### {head}\nP(в каталоге) = **{p_in:.0%}** (калибровано)."
    return (f"### Похоже, товара этой категории нет в каталоге\n"
            f"P(в каталоге) = **{p_in:.0%}**. Показываю ближайшее (обобщение модели):")


# ===== Вкладка 1: Lens =====
def detect_fn(img):
    try:
        if img is None:
            return None, gr.update(choices=["Всё изображение"], value="Всё изображение"), [], None
        img = _prep(img)
        boxes = detect_objects(img)
        annotated = draw_boxes(img, boxes) if boxes else img
        choices = ["Всё изображение"] + [f"Объект {i + 1}" for i in range(len(boxes))]
        return annotated, gr.update(choices=choices, value="Всё изображение"), boxes, img
    except Exception as e:
        print(f"[warn] detect_fn: {type(e).__name__}: {e}")
        return None, gr.update(choices=["Всё изображение"], value="Всё изображение"), [], None


def search_fn(img, boxes, choice):
    try:
        if img is None:
            return "Загрузите фото и нажмите «1. Найти объекты».", []
        if choice and choice != "Всё изображение" and boxes:
            query = crop(img, boxes[int(choice.split()[-1]) - 1])
        else:
            query = img
        files, p_in, max_cos, cat, frac = VS.search(query, topk=TOPK)
        return _status_visual(p_in, cat, frac), files
    except Exception as e:
        print(f"[warn] search_fn: {type(e).__name__}: {e}")
        return "### Не удалось обработать запрос", []


# ===== CLIP: текст / гибрид =====
@torch.no_grad()
def _clip_image(img):
    return _norm(clip_model.encode_image(clip_preprocess(_prep(img)).unsqueeze(0)).float().numpy())


@torch.no_grad()
def _clip_text(text):
    return _norm(clip_model.encode_text(clip_tokenizer([text[:200]])).float().numpy())


def _clip_search(vec):
    sims = GAL_CLIP @ vec[0]
    order = np.argsort(-sims)[:TOPK]
    cats = [CATS[i] for i in order]
    cat, cnt = Counter(cats).most_common(1)[0]
    name = CAT_RU.get(cat, cat)
    return f"### Результаты — преимущественно «{name}» ({cnt / len(cats):.0%})", [THUMBS[i] for i in order]


def search_text(text):
    try:
        if not text or not text.strip():
            return "Введите текстовый запрос.", []
        return _clip_search(_clip_text(text))
    except Exception as e:
        print(f"[warn] search_text: {type(e).__name__}: {e}")
        return "### Не удалось обработать запрос", []


def search_hybrid(img, text, alpha):
    try:
        has_img, has_txt = img is not None, bool(text and text.strip())
        if not has_img and not has_txt:
            return "Загрузите фото и/или введите текст.", []
        v = np.zeros((1, GAL_CLIP.shape[1]), dtype="float32")
        if has_img:
            v = v + (1 - alpha) * _clip_image(img)
        if has_txt:
            v = v + alpha * _clip_text(text)
        return _clip_search(_norm(v))
    except Exception as e:
        print(f"[warn] search_hybrid: {type(e).__name__}: {e}")
        return "### Не удалось обработать запрос", []


with gr.Blocks(title="Visual Search для e-commerce") as demo:
    gr.Markdown("# Visual Search для e-commerce\n"
                "Поиск по фото (детекция + ConvNeXt + FAISS, калиброванная уверенность), "
                "по тексту и гибрид (CLIP).")

    with gr.Tab("Поиск по фото (Lens)"):
        gr.Markdown("**Шаг 1** — найди объекты (детекция вырезает товар из фона). "
                    "**Шаг 2** — выбери объект и запусти поиск.")
        with gr.Row():
            with gr.Column():
                img_in = gr.Image(type="pil", label="Фото")
                detect_btn = gr.Button("1. Найти объекты")
            with gr.Column():
                annotated = gr.Image(label="Найденные объекты")
                obj_radio = gr.Radio(choices=["Всё изображение"], value="Всё изображение",
                                     label="Что искать")
        search_btn = gr.Button("2. Найти похожие", variant="primary")
        status = gr.Markdown()
        results = gr.Gallery(label="Похожие товары", columns=6)

        st_boxes = gr.State([])
        st_img = gr.State(None)
        detect_btn.click(detect_fn, img_in, [annotated, obj_radio, st_boxes, st_img])
        search_btn.click(search_fn, [st_img, st_boxes, obj_radio], [status, results])

    with gr.Tab("Поиск по тексту"):
        gr.Markdown("Опиши товар словами (CLIP).")
        txt_in = gr.Textbox(label="Запрос", placeholder="red leather handbag")
        txt_btn = gr.Button("Найти", variant="primary")
        txt_status = gr.Markdown()
        txt_out = gr.Gallery(label="Результаты", columns=6)
        txt_btn.click(search_text, txt_in, [txt_status, txt_out])

    with gr.Tab("Гибрид: фото + текст"):
        gr.Markdown("Фото + текстовая поправка (CLIP).")
        with gr.Row():
            h_img = gr.Image(type="pil", label="Фото")
            h_txt = gr.Textbox(label="Поправка", placeholder="but in blue")
        h_alpha = gr.Slider(0.0, 1.0, value=0.5, step=0.05, label="0 = фото, 1 = текст")
        h_btn = gr.Button("Найти", variant="primary")
        h_status = gr.Markdown()
        h_out = gr.Gallery(label="Результаты", columns=6)
        h_btn.click(search_hybrid, [h_img, h_txt, h_alpha], [h_status, h_out])

demo.queue()

if __name__ == "__main__":
    # Публичная ссылка включается переменной окружения, чтобы она никогда
    # не поднималась случайно: GRADIO_SHARE=1 python app.py
    demo.launch(
        allowed_paths=[THUMBS_DIR],
        max_file_size="10mb",
        share=os.getenv("GRADIO_SHARE", "0") == "1",
    )
