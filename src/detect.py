from PIL import ImageDraw

_yolo = None


def get_detector(weights="yolo11n.pt"):
    global _yolo
    if _yolo is None:
        from ultralytics import YOLO  # Ultralytics только при детекции
        _yolo = YOLO(weights)
    return _yolo


def detect_objects(img, conf=0.25, max_boxes=6):
    """Class-agnostic: боксы (x1,y1,x2,y2) по убыванию площади. Класс не используется."""
    det = get_detector()
    r = det(img, conf=conf, verbose=False)[0]
    boxes = []
    for b in r.boxes:
        x1, y1, x2, y2 = (float(v) for v in b.xyxy[0].tolist())
        boxes.append(((x1, y1, x2, y2), (x2 - x1) * (y2 - y1)))
    boxes.sort(key=lambda t: t[1], reverse=True)
    return [b[0] for b in boxes[:max_boxes]]


def draw_boxes(img, boxes):
    """Пронумерованные боксы для Lens-UX."""
    im = img.convert("RGB").copy()
    d = ImageDraw.Draw(im)
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        d.rectangle([x1, y1, x2, y2], outline=(255, 90, 0), width=3)
        d.text((x1 + 4, y1 + 4), str(i + 1), fill=(255, 90, 0))
    return im


def crop(img, box):
    x1, y1, x2, y2 = (int(v) for v in box)
    return img.crop((x1, y1, x2, y2))



