"""Matrix Factorization: 편향을 포함한 정규화 잠재 요인 모델.

r̂(u,i) = μ + b_u + b_i + p_u·q_i
min Σ (r_ui − r̂_ui)² + λ_f(‖p_u‖² + ‖q_i‖²) + λ_b(b_u² + b_i²)
- r_ui: 공통 점수 표에 log1p를 적용한 값. 상호작용이 없는 (사용자, 제품) 쌍을 무작위로 뽑아
  목표값 0으로 함께 학습한다(negative sampling). 미니배치 SGD, seed 고정.
- 추천: b_i + p_u·q_i 순위, 이미 구매한 제품 제외. 점수 표에 칸이 없는 사용자는 인기순으로 채운다.
"""
import time

import numpy as np
import pandas as pd

from ..common import (build_popular_items, build_purchased_matrix, build_score_table,
                      fill_with_popular, resolve_target_users, summarize_sparse)


def _segment_mean(index, grad):
    """같은 인덱스가 배치에 여러 번 나오면 기울기를 평균낸다.
    입력: 인덱스 배열(길이 B), 기울기 배열(B, ...) / 출력: (고유 인덱스, 평균 기울기)"""
    order = np.argsort(index, kind="stable")
    sorted_idx = index[order]
    starts = np.flatnonzero(np.r_[True, sorted_idx[1:] != sorted_idx[:-1]])
    counts = np.diff(np.r_[starts, len(sorted_idx)])
    summed = np.add.reduceat(grad[order], starts, axis=0)
    return sorted_idx[starts], summed / counts.reshape((-1,) + (1,) * (grad.ndim - 1))


def train_mf(score_matrix, config, log=print):
    """편향 포함 잠재 요인 모델을 negative sampling + 미니배치 SGD로 학습한다.

    입력: 사용자×제품 CSR 점수 행렬(build_score_table 결과), 설정(MF_CONFIG)
    출력: dict(P, Q, bu, bi, mu, history=에폭별 학습 RMSE)
    """
    coo = score_matrix.tocoo()
    pu, pi = coo.row.astype(np.int32), coo.col.astype(np.int32)
    target = np.log1p(coo.data) if config["target"] == "log1p" else coo.data.astype(np.float64)
    n_users, n_items = score_matrix.shape
    n_pos = len(pu)
    n_neg = int(n_pos * config["neg_ratio"])
    k, lr = int(config["n_factors"]), float(config["lr"])
    lf, lb = float(config["reg_factor"]), float(config["reg_bias"])

    rng = np.random.default_rng(config["seed"])
    P = rng.normal(0, config["init_std"], (n_users, k)).astype(np.float32)
    Q = rng.normal(0, config["init_std"], (n_items, k)).astype(np.float32)
    bu = np.zeros(n_users, np.float32)
    bi = np.zeros(n_items, np.float32)
    mu = float(target.sum() / (n_pos + n_neg))   # 음성(목표값 0)까지 포함한 전체 평균

    history = []
    for epoch in range(int(config["epochs"])):
        start = time.time()
        rng = np.random.default_rng([config["seed"], epoch])   # 에폭별 고정 난수 → 재현 가능
        # 음성 쌍: 관측 쌍과 같은 사용자 분포, 제품은 균등 무작위
        neg_u = pu[rng.integers(0, n_pos, n_neg)]
        neg_i = rng.integers(0, n_items, n_neg).astype(np.int32)
        U = np.concatenate([pu, neg_u])
        I = np.concatenate([pi, neg_i])
        R = np.concatenate([target, np.zeros(n_neg)]).astype(np.float32)
        perm = rng.permutation(len(U))
        sse = 0.0
        for s in range(0, len(perm), int(config["batch_size"])):
            b = perm[s:s + int(config["batch_size"])]
            u, i, r = U[b], I[b], R[b]
            p_u, q_i = P[u], Q[i]
            err = r - (mu + bu[u] + bi[i] + np.einsum("ij,ij->i", p_u, q_i))
            sse += float(err @ err)
            rows, g = _segment_mean(u, err[:, None] * q_i - lf * p_u); P[rows] += lr * g
            cols, g = _segment_mean(i, err[:, None] * p_u - lf * q_i); Q[cols] += lr * g
            rows, g = _segment_mean(u, err - lb * bu[u]); bu[rows] += lr * g
            cols, g = _segment_mean(i, err - lb * bi[i]); bi[cols] += lr * g
        history.append((sse / len(perm)) ** 0.5)
        log(f"  epoch {epoch + 1}/{config['epochs']}  학습 RMSE {history[-1]:.4f}  ({time.time() - start:.1f}s)")
    return {"P": P, "Q": Q, "bu": bu, "bi": bi, "mu": mu, "history": history}


def recommend_mf(model, score_matrix, purchased, user_rows, user_ids, item_ids, popular_items, config):
    """학습된 MF로 사용자별 상위 top_k 추천 목록을 만든다.

    입력: 모델, 점수 행렬, 구매 이진 행렬(CSR), 대상 사용자 행 번호, 행/열 번호→ID, 인기 순서 제품 ID, 설정
    출력: DataFrame[user_id, item_id, rank, score, from_fallback]
    """
    top_k, chunk = int(config["top_k"]), int(config["user_chunk_size"])
    P, Q, bi = model["P"], model["Q"], model["bi"]
    has_history = np.diff(score_matrix.tocsr().indptr) > 0
    purchased = purchased.tocsr()
    popular_cols = pd.Index(item_ids).get_indexer(popular_items)
    popular_cols = popular_cols[popular_cols >= 0]
    empty = np.array([], dtype=np.int64)

    frames = []
    for s in range(0, len(user_rows), chunk):
        rows = user_rows[s:s + chunk]
        scores = P[rows] @ Q.T + bi[None, :]
        out_u, out_i, out_r, out_s, out_f = [], [], [], [], []
        for j, row in enumerate(rows):
            seen = purchased.indices[purchased.indptr[row]:purchased.indptr[row + 1]]
            if has_history[row]:
                v = scores[j].copy()
                v[seen] = -np.inf
                cand = np.argpartition(-v, top_k)[:top_k]
                cols = cand[np.lexsort((cand, -v[cand]))]   # 점수 내림차순, 동점은 제품 ID 오름차순
                vals, fb = v[cols], False
            else:
                cols = fill_with_popular(empty, seen, popular_cols, top_k)
                vals, fb = np.full(len(cols), np.nan), True
            out_u.append(np.full(len(cols), row)); out_i.append(cols)
            out_r.append(np.arange(1, len(cols) + 1)); out_s.append(vals)
            out_f.append(np.full(len(cols), fb))
        frames.append(pd.DataFrame({
            "user_id": user_ids[np.concatenate(out_u)], "item_id": item_ids[np.concatenate(out_i)],
            "rank": np.concatenate(out_r), "score": np.concatenate(out_s),
            "from_fallback": np.concatenate(out_f),
        }))
    return pd.concat(frames, ignore_index=True)


def run_mf(train_df, mf_config, base_config, target_users):
    """MF 전체 실행: 점수 표 → 학습 → 추천.

    입력: 학습 DataFrame, MF 설정, 공통 설정(컬럼명 등), 추천 대상 사용자 ID
    출력: (추천 DataFrame, 정보 dict)
    """
    table_config = dict(base_config, event_scores=mf_config["event_scores"], score_agg=mf_config["score_agg"])
    table = build_score_table(train_df, table_config)
    purchased = build_purchased_matrix(train_df, table["user_ids"], table["item_ids"], base_config)
    popular_items = build_popular_items(train_df, table["item_ids"], base_config)
    user_rows, n_skipped = resolve_target_users(table["user_ids"], target_users)
    model = train_mf(table["matrix"], mf_config)
    recs = recommend_mf(model, table["matrix"], purchased, user_rows, table["user_ids"],
                        table["item_ids"], popular_items, mf_config)
    info = {"score_table": summarize_sparse(table["matrix"]), "n_target_users": len(user_rows),
            "n_skipped_users": n_skipped, "n_fallback_users": int(recs.groupby("user_id")["from_fallback"].all().sum()),
            "train_rmse": model["history"]}
    return recs, info, model
