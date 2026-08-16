from src.dataset import category_of, parse_sop


def test_category_of():
    assert category_of("data/SOP/cabinet_final/123.JPG") == "cabinet"
    assert category_of("/x/coffee_maker_final/1.jpg") == "coffee_maker"


def test_parse_sop(tmp_path):
    (tmp_path / "Ebay_test.txt").write_text(
        "image_id class_id super_class_id path\n"
        "1 5 2 mug_final/a.jpg\n"
        "2 5 2 mug_final/b.jpg\n"
    )
    paths, labels = parse_sop(str(tmp_path), "test")
    assert labels == [5, 5]
    assert paths[0].endswith("mug_final/a.jpg")
    assert len(paths) == 2




