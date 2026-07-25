import numpy as np


def re_ranking(original_dist, q_num, k1=20, k2=6, lambda_value=0.3):
    """Каноническое k-reciprocal re-ranking (Zhong et al., 2017).
    original_dist: (all, all), all = q_num + g_num, >=0, диагональ 0.
    Возвращаю переоценённые расстояния запрос -> галерея формы (q_num, g_num)."""
    original_dist = np.transpose(original_dist / np.max(original_dist, axis=0))
    V = np.zeros_like(original_dist).astype(np.float32)
    initial_rank = np.argsort(original_dist).astype(np.int32)
    all_num = original_dist.shape[0]

    for i in range(all_num):
        # k-reciprocal множество: взаимные k-соседи объекта i
        forward = initial_rank[i, :k1 + 1]
        backward = initial_rank[forward, :k1 + 1]
        fi = np.where(backward == i)[0]
        k_recip = forward[fi]
        k_recip_exp = k_recip
        # Расширяю окрестность «полусоседями» при сильном пересечении
        for cand in k_recip:
            cand_fwd = initial_rank[cand, :int(np.around(k1 / 2)) + 1]
            cand_bwd = initial_rank[cand_fwd, :int(np.around(k1 / 2)) + 1]
            fi_c = np.where(cand_bwd == cand)[0]
            cand_recip = cand_fwd[fi_c]
            if len(np.intersect1d(cand_recip, k_recip)) > 2.0 / 3 * len(cand_recip):
                k_recip_exp = np.append(k_recip_exp, cand_recip)
        k_recip_exp = np.unique(k_recip_exp)
        weight = np.exp(-original_dist[i, k_recip_exp])
        V[i, k_recip_exp] = weight / np.sum(weight)

    original_dist = original_dist[:q_num, ]
    # Локальное расширение запроса усреднением по k2 ближайшим
    if k2 != 1:
        V_qe = np.zeros_like(V, dtype=np.float32)
        for i in range(all_num):
            V_qe[i, :] = np.mean(V[initial_rank[i, :k2], :], axis=0)
        V = V_qe

    invIndex = [np.where(V[:, i] != 0)[0] for i in range(all_num)]
    jaccard = np.zeros_like(original_dist, dtype=np.float32)
    for i in range(q_num):
        temp_min = np.zeros((1, all_num), dtype=np.float32)
        ind_nz = np.where(V[i, :] != 0)[0]
        ind_img = [invIndex[ind] for ind in ind_nz]
        for j in range(len(ind_nz)):
            temp_min[0, ind_img[j]] += np.minimum(V[i, ind_nz[j]], V[ind_img[j], ind_nz[j]])
        jaccard[i] = 1 - temp_min / (2.0 - temp_min)

    final = jaccard * (1 - lambda_value) + original_dist * lambda_value
    return final[:q_num, q_num:]


def rerank_shortlist(q_emb, cand_emb, k1=20, k2=6, lambda_value=0.3):
    """Переупорядочиваю шортлист кандидатов для одного запроса.
    q_emb: (d,), cand_emb: (M, d), всё L2-нормировано.
    Отдаю индексы в cand_emb, лучший первым."""
    S = np.vstack([q_emb[None, :], cand_emb]).astype(np.float32)
    dist = (1.0 - S @ S.T).astype(np.float32)   # 1 - cos, диапазон [0, 2]
    np.fill_diagonal(dist, 0.0)                  # Страхую диагональ от -0/шумов
    final = re_ranking(dist, q_num=1, k1=k1, k2=k2, lambda_value=lambda_value)
    return np.argsort(final[0])



