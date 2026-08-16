import numpy as np
from src.metrics import recall_at_k, map_at_r


def test_recall_perfect_pairs():
    emb = np.array([[1., 0.], [0.99, 0.02], [0., 1.], [0.02, 0.99]], dtype="float32")
    labels = np.array([0, 0, 1, 1])
    assert recall_at_k(emb, labels, ks=(1,))["R@1"] == 1.0


def test_recall_self_excluded():
    # Все метки уникальны -> "одноклассников" (кроме self) нет -> R@1=0
    assert recall_at_k(np.eye(4, dtype="float32"), np.array([0, 1, 2, 3]), ks=(1,))["R@1"] == 0.0


def test_recall_monotonic():
    rng = np.random.default_rng(0)
    emb = rng.standard_normal((50, 8)).astype("float32")
    labels = rng.integers(0, 5, 50)
    r = recall_at_k(emb, labels, ks=(1, 10, 20))
    assert r["R@1"] <= r["R@10"] <= r["R@20"]


def test_map_at_r_perfect():
    emb = np.array([[1., 0.], [0.99, 0.01], [0.98, 0.02],
                    [0., 1.], [0.01, 0.99], [0.02, 0.98]], dtype="float32")
    labels = np.array([0, 0, 0, 1, 1, 1])
    assert abs(map_at_r(emb, labels) - 1.0) < 1e-6


def test_map_at_r_singletons():
    # У всех метка уникальна -> R=0 для всех -> корректно возвращает 0, без деления на ноль
    assert map_at_r(np.eye(3, dtype="float32"), np.array([0, 1, 2])) == 0.0




