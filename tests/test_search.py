from pathlib import Path
import pytest

CKPT = "ckpt_convnext_small_avg_mtl1.0.pth"
ASSETS = Path("demo_assets")
_skip = not (Path(CKPT).exists() and (ASSETS / "manifest.json").exists())


@pytest.mark.skipif(_skip, reason="Нужны чекпойнт и demo_assets (не в CI)")
def test_visualsearch_outputs_valid():
    from PIL import Image
    from src.search import VisualSearch
    vs = VisualSearch(CKPT, assets=str(ASSETS), device="cpu")
    files, p_in, max_cos, cat, frac = vs.search(Image.open(ASSETS / "thumbs" / "000000.jpg"))
    assert len(files) == 12
    assert 0.0 <= p_in <= 1.0            # Калиброванная вероятность в [0,1]
    assert -1.0 <= max_cos <= 1.0
    assert 0.0 < frac <= 1.0





