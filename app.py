import json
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

from src.model import EmbeddingNet, build_eval_transform

DEVICE = "cpu"
ASSETS = Path("demo_assets")
THUMBS_DIR = (ASSETS / "thumbs").resolve()
CKPT = "best_arcface_v2.pth"
CLIP_MODEL = "ViT-B-32"
CLIP_PRETRAINED = "laion2b_s34b_b79k"
TOPK = 12

SAME_ITEM = 0.60        # ArcFace: выше -> тот же товар (надёжно)
CAT_DOMINANCE = 0.50    # Доля одной категории в top-k -> категория найдена

CAT_RU = {
    "bicycle": "велосипеды", "cabinet": "шкафы", "chair": "стулья",
    "coffee_maker": "кофеварки", "fan": "вентиляторы", "kettle": "чайники",
    "lamp": "лампы", "mug": "кружки", "sofa": "диваны", "stapler": "степлеры",
    "table": "столы", "toaster": "тостеры",
}

_state = torch.load(CKPT, map_location=DEVICE, weights_only=True)
arc_model = EmbeddingNet(emb_dim=_state["emb_dim"],
                         pooling=_state.get("pooling", "gem"), pretrained=False)
arc_model.load_state_dict(_state["model"])
arc_model.eval()
arc_tf = build_eval_transform(arc_model.backbone)

_manifest = json.loads((ASSETS / "manifest.json").read_text(encoding="utf-8"))
THUMBS = [str(THUMBS_DIR / m["file"]) for m in _manifest]
CATS = [m.get("category", "?") for m in _manifest]
HNSW = faiss.read_index(str(ASSETS / "gallery_hnsw.faiss"))
HNSW.hnsw.efSearch = 64
GAL_CLIP = np.load(ASSETS / "gallery_clip.npy").astype("float32")

clip_model, _, clip_preprocess = open_clip.create_model_and_transforms(
    CLIP_MODEL, pretrained=CLIP_PRETRAINED)
clip_model.eval()
clip_tokenizer = open_clip.get_tokenizer(CLIP_MODEL)


def _norm(v):
    return v / np.linalg.norm(v, axis=1, keepdims=True)


def _prep(img):
    img = img.convert("RGB")
    if max(img.size) > MAX_SIDE:
        img.thumbnail((MAX_SIDE, MAX_SIDE))
    return img


def _status(best, cats, same_item=True):
    # Решение по согласованности категорий соседей, а не по абсолютному сходству.
    # SEC: в вывод идут только числа и имена категорий из фиксированного словаря.
    if not cats:
        return f"### Ничего не найдено\nСходство: **{best:.2f}**."
    if same_item and best >= SAME_ITEM:
        return f"### Найден тот же или очень близкий товар\nСходство: **{best:.2f}**."
    cat, cnt = Counter(cats).most_common(1)[0]
    frac = cnt / len(cats)
    if frac >= CAT_DOMINANCE:
        name = CAT_RU.get(cat, cat)
        return (f"### Точного совпадения нет, но категория найдена: «{name}»\n"
                f"Идентичного товара, скорее всего, нет — но {int(frac*100)}% выдачи "
                f"относится к категории «{name}» (сходство {best:.2f}). Вот эти товары:")
    return (f"### Похоже, товаров этой категории в каталоге нет\n"
            f"Соседи разнородны — согласованной категории нет (сходство {best:.2f}). "
            f"Показываю ближайшее, это демонстрирует обобщение модели:")


def _safe(fn):
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except Exception as e:
            print(f"[warn] {fn.__name__}: {type(e).__name__}: {e}")
            return "### Не удалось обработать запрос", []
    wrapper.__name__ = fn.__name__
    return wrapper


@_safe
@torch.no_grad()
def search_image(img):
    if img is None:
        return "Загрузите фото товара.", []
    x = arc_tf(_prep(img)).unsqueeze(0)
    emb = np.ascontiguousarray(_norm(arc_model(x).numpy().astype("float32")))
    D, I = HNSW.search(emb, TOPK)
    idx = [i for i in I[0] if i >= 0]
    best = float(np.clip(1.0 - D[0][0] / 2.0, -1.0, 1.0))
    return _status(best, [CATS[i] for i in idx], same_item=True), [THUMBS[i] for i in idx]


@torch.no_grad()
def _clip_image(img):
    x = clip_preprocess(_prep(img)).unsqueeze(0)
    return _norm(clip_model.encode_image(x).float().numpy())


@torch.no_grad()
def _clip_text(text):
    tok = clip_tokenizer([text[:200]])
    return _norm(clip_model.encode_text(tok).float().numpy())


def _search_clip(vec):
    sims = GAL_CLIP @ vec[0]
    order = np.argsort(-sims)[:TOPK]
    return list(order), float(sims[order[0]])


@_safe
def search_text(text):
    if not text or not text.strip():
        return "Введите текстовый запрос.", []
    order, best = _search_clip(_clip_text(text))
    return _status(best, [CATS[i] for i in order], same_item=False), [THUMBS[i] for i in order]


@_safe
def search_hybrid(img, text, alpha):
    has_img, has_txt = img is not None, bool(text and text.strip())
    if not has_img and not has_txt:
        return "Загрузите фото и/или введите текст.", []
    v = np.zeros((1, GAL_CLIP.shape[1]), dtype="float32")
    if has_img:
        v = v + (1 - alpha) * _clip_image(img)
    if has_txt:
        v = v + alpha * _clip_text(text)
    order, best = _search_clip(_norm(v))
    return _status(best, [CATS[i] for i in order], same_item=False), [THUMBS[i] for i in order]


with gr.Blocks(title="Visual Search для e-commerce") as demo:
    gr.Markdown("# Visual Search для e-commerce\n"
                "Поиск похожих товаров по фото (дообученная ArcFace + FAISS), "
                "по тексту и по их сочетанию (CLIP).")

    with gr.Tab("Поиск по фото"):
        gr.Markdown("Загрузи фото товара — найду визуально похожие "
                    "(ArcFace-модель, R@1 ≈ 80% на SOP).")
        img_in = gr.Image(type="pil", label="Фото товара")
        img_btn = gr.Button("Найти похожие", variant="primary")
        img_status = gr.Markdown()
        img_out = gr.Gallery(label="Похожие товары", columns=6)
        img_btn.click(search_image, img_in, [img_status, img_out])

    with gr.Tab("Поиск по тексту"):
        gr.Markdown("Опиши товар словами — найду по смыслу (CLIP).")
        txt_in = gr.Textbox(label="Текстовый запрос", placeholder="red leather handbag")
        txt_btn = gr.Button("Найти", variant="primary")
        txt_status = gr.Markdown()
        txt_out = gr.Gallery(label="Результаты", columns=6)
        txt_btn.click(search_text, txt_in, [txt_status, txt_out])

    with gr.Tab("Гибрид: фото + текст"):
        gr.Markdown("Фото задаёт «что искать», текст — поправку. "
                    "Ползунок задаёт баланс между ними.")
        with gr.Row():
            h_img = gr.Image(type="pil", label="Фото-образец")
            h_txt = gr.Textbox(label="Текстовая поправка", placeholder="but in blue")
        h_alpha = gr.Slider(0.0, 1.0, value=0.5, step=0.05,
                            label="Баланс: 0 = только фото, 1 = только текст")
        h_btn = gr.Button("Найти", variant="primary")
        h_status = gr.Markdown()
        h_out = gr.Gallery(label="Результаты", columns=6)
        h_btn.click(search_hybrid, [h_img, h_txt, h_alpha], [h_status, h_out])

demo.queue()

if __name__ == "__main__":
    demo.launch(allowed_paths=[str(THUMBS_DIR)], max_file_size="10mb")




