import numpy as np
from sklearn.metrics import roc_auc_score
from src.ood_bench import knn_ood_score


def test_knn_ood_perfect_separation():
    # ID-запросы (= референс) кучно у [1,0] 
    # OOD ортогональны -> далеко
    ref = np.array([[1., 0.], [0.99, 0.02], [0.98, 0.03]], dtype="float32")
    ood_q = np.array([[0., 1.], [0.02, 0.99]], dtype="float32")
    s_id = knn_ood_score(ref, ref, k=1, exclude_self=True)
    s_ood = knn_ood_score(ref, ood_q, k=1, exclude_self=False)
    assert s_ood.min() > s_id.max()          # OOD-скор у OOD выше, чем у ID
    y = np.concatenate([np.zeros(len(ref)), np.ones(len(ood_q))])
    assert roc_auc_score(y, np.concatenate([s_id, s_ood])) == 1.0   # Идеальная сепарация




