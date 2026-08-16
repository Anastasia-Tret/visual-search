from PIL import Image
from src.detect import crop


def test_crop_within_bounds():
    img = Image.new("RGB", (100, 80), "white")
    assert crop(img, (10, 20, 60, 70)).size == (50, 50)


def test_crop_full_image():
    img = Image.new("RGB", (64, 48), "white")
    assert crop(img, (0, 0, 64, 48)).size == (64, 48)



