"""Item-based Collaborative Filtering.

점수 표(이벤트별 점수) → 제품 유사도 → 제품마다 상위 top_n_neighbors개 이웃만 남김 → 사용자 점수
score(u, i) = Σ_j s(i, j) · r(u, j)  (사용자가 접한 제품 j 중 i의 이웃만 합에 들어간다)
"""
import numpy as np
import scipy.sparse as sp

from ..common import (build_popular_items, build_purchased_matrix, build_score_table,
                      check_item_matrix_size, make_recommendations, resolve_target_users,
                      summarize_sparse)


def _safe_divide(numerator, denominator):
    """분모가 0인 칸은 0으로 두는 나눗셈 (NaN, inf 방지). 입력/출력: 같은 모양의 배열"""
    out = np.zeros(np.broadcast(numerator, denominator).shape, dtype=np.float64)
    np.divide(numerator, denominator, out=out, where=denominator > 0)
    return out


def _cosine_block(matrix, block_items):
    """블록 제품과 모든 제품 사이의 cosine. 입력: 사용자×제품 CSR, 제품 인덱스 / 출력: 블록×전체 배열"""
    numerator = (matrix.T.tocsr()[block_items] @ matrix).toarray()
    norms = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=0)).ravel())
    return _safe_divide(numerator, np.outer(norms[block_items], norms))


def similarity_cosine(score_matrix, block_items):
    """cosine: 제품을 '사용자별 점수' 벡터로 보고 계산(빈칸 = 0).
    입력: 사용자×제품 희소 점수 행렬, 제품 인덱스 블록 / 출력: (블록 크기 × 전체 제품 수) 배열"""
    return _cosine_block(score_matrix.tocsr().astype(np.float64), block_items)


def similarity_jaccard(score_matrix, block_items):
    """jaccard: 접했는지만 본다. |둘 다 접한 사용자| / |하나라도 접한 사용자|.
    입력: 사용자×제품 희소 점수 행렬, 제품 인덱스 블록 / 출력: (블록 크기 × 전체 제품 수) 배열"""
    binary = score_matrix.tocsr(copy=True).astype(np.float64)
    binary.data = (binary.data > 0).astype(np.float64)
    binary.eliminate_zeros()
    both = (binary.T.tocsr()[block_items] @ binary).toarray()
    counts = np.asarray(binary.sum(axis=0)).ravel()
    either = counts[block_items][:, None] + counts[None, :] - both
    return _safe_divide(both, either)


def similarity_centered_cosine(score_matrix, block_items):
    """centered_cosine: 제품마다 '점수가 있는 칸'의 평균을 빼고(빈칸은 0 유지) cosine 계산.
    입력: 사용자×제품 희소 점수 행렬, 제품 인덱스 블록 / 출력: (블록 크기 × 전체 제품 수) 배열"""
    centered = score_matrix.tocsc(copy=True).astype(np.float64)
    centered.eliminate_zeros()
    n_rated = np.diff(centered.indptr)
    item_means = _safe_divide(np.asarray(centered.sum(axis=0)).ravel(), n_rated)
    centered.data -= np.repeat(item_means, n_rated)
    return _cosine_block(centered.tocsr(), block_items)


# 유사도 등록 표: 이름 → 함수(희소 점수 행렬, 제품 인덱스 블록) → (블록 × 전체 제품) 유사도 배열
# 새 유사도는 같은 규약의 함수를 만들어 여기에 추가하면 된다.
SIMILARITY_REGISTRY = {
    "cosine": similarity_cosine,
    "jaccard": similarity_jaccard,
    "centered_cosine": similarity_centered_cosine,
}


def get_similarity_function(name, registry):
    """등록 표에서 유사도 함수를 찾는다. 없으면 사용 가능한 이름 목록과 함께 오류."""
    if name not in registry:
        raise ValueError(f"지원하지 않는 유사도 '{name}'. 사용 가능: {sorted(registry)}")
    return registry[name]


def keep_top_neighbors(sim_block, top_n):
    """블록의 제품마다 유사도가 큰 상위 top_n개 이웃만 남긴다(동점은 제품 ID 오름차순).

    입력: (블록 × 전체 제품) 유사도 배열, top_n(None이면 제한 없음)
    출력: 같은 모양의 CSR 행렬 (유사도 0인 칸은 저장하지 않음)
    """
    n_rows, n_cols = sim_block.shape
    if top_n is None or top_n >= n_cols:
        return sp.csr_matrix(sim_block)
    if top_n <= 0:
        raise ValueError(f"top_n_neighbors는 1 이상이거나 None이어야 합니다: {top_n}")
    kth = -np.partition(-sim_block, top_n - 1, axis=1)[:, top_n - 1]   # 행마다 top_n번째로 큰 값
    rows, cols = np.nonzero((sim_block >= kth[:, None]) & (sim_block != 0))
    vals = sim_block[rows, cols]
    order = np.lexsort((cols, -vals, rows))
    rows, cols, vals = rows[order], cols[order], vals[order]
    counts = np.bincount(rows, minlength=n_rows)
    rank_in_row = np.arange(len(rows)) - np.repeat(np.cumsum(counts) - counts, counts)
    keep = rank_in_row < top_n
    return sp.csr_matrix((vals[keep], (rows[keep], cols[keep])), shape=(n_rows, n_cols))


def build_item_similarity(score_matrix, similarity_fn, top_n, block_size, max_gb):
    """제품×제품 유사도 행렬 S를 제품 블록 단위로 계산해 희소 행렬로 쌓는다.

    입력: 사용자×제품 점수 행렬, 유사도 함수, 이웃 수, 블록 크기, 크기 한도(GB)
    출력: CSR S (S[i, j] = i의 이웃으로 남은 j와의 유사도, 대각선 0)
    """
    n_items = score_matrix.shape[1]
    blocks, nnz = [], 0
    for start in range(0, n_items, block_size):
        block_items = np.arange(start, min(start + block_size, n_items))
        sim = np.asarray(similarity_fn(score_matrix, block_items), dtype=np.float64)
        if sim.shape != (len(block_items), n_items):
            raise ValueError(f"유사도 함수 출력 모양이 {sim.shape}입니다. "
                             f"({len(block_items)}, {n_items})이어야 합니다.")
        sim = np.nan_to_num(sim, nan=0.0, posinf=0.0, neginf=0.0)
        sim[np.arange(len(block_items)), block_items] = 0.0   # 자기 자신과의 유사도 제거
        blocks.append(keep_top_neighbors(sim, top_n))
        nnz += blocks[-1].nnz
        check_item_matrix_size(nnz, block_items[-1] + 1, n_items, max_gb, "Item-based CF")
    return sp.vstack(blocks, format="csr") if blocks else sp.csr_matrix((0, n_items))


def run_item_based_cf(train_df, config, registry):
    """Item-based CF 전체 실행.

    입력: 학습 DataFrame, 설정, 유사도 등록 표
    출력: (추천 DataFrame, 정보 dict)
    score(u, i) = Σ_j s(i, j) × r(u, j)
    ※ 수업 공식의 가중 평균(Σ s·r / Σ s) 대신 분모 없는 합산을 쓴다: 순위 추천에서 가중 평균은 이웃이 하나뿐이어도 높은 점수가 나오기 때문이다.
    """
    similarity_fn = get_similarity_function(config["similarity"], registry)
    table = build_score_table(train_df, config)
    sim = build_item_similarity(table["matrix"], similarity_fn, config["top_n_neighbors"],
                                int(config["block_size"]), config["max_item_matrix_gb"])
    purchased = build_purchased_matrix(train_df, table["user_ids"], table["item_ids"], config)
    popular_items = build_popular_items(train_df, table["item_ids"], config)
    user_rows, n_skipped = resolve_target_users(table["user_ids"], config["target_users"])
    # (사용자×j 점수) @ (j×i 유사도 = Sᵀ) → score(u, i) = Σ_j r(u, j)·s(i, j)
    recs = make_recommendations(table["matrix"], sim.T.tocsr(), purchased, user_rows,
                                table["user_ids"], table["item_ids"], popular_items, config)
    info = {"score_table": summarize_sparse(table["matrix"]), "similarity": summarize_sparse(sim),
            "n_items": len(table["item_ids"]),
            "n_target_users": len(user_rows), "n_skipped_users": n_skipped}
    return recs, info
