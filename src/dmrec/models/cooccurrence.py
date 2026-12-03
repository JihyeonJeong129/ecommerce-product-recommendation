"""Co-occurrence 기준선: 이진(접함 여부) 행렬 + 정규화 없는 동시 등장 횟수.

- 동시 등장 표 C = BᵀB (대각선 0): 제품 i와 j를 모두 접한 사용자 수
- 후보 점수 = 사용자가 접한 제품마다 그 제품과의 동시 등장 횟수의 합
"""
import numpy as np
import scipy.sparse as sp

from ..common import (build_popular_items, build_purchased_matrix, build_score_table,
                      check_item_matrix_size, make_recommendations, resolve_target_users,
                      summarize_sparse)


def build_binary_matrix(score_matrix):
    """점수 표를 이진 표로 바꾼다(점수 > 0이면 1). 입력: CSR 점수 행렬 / 출력: CSR 이진 행렬"""
    binary = score_matrix.tocsr(copy=True).astype(np.float64)
    binary.data = (binary.data > 0).astype(np.float64)
    binary.eliminate_zeros()
    return binary


def build_cooccurrence_matrix(binary, block_size, max_gb):
    """제품×제품 동시 등장 표: C[i, j] = 제품 i와 j를 모두 접한 사용자 수, 대각선은 0.

    입력: 사용자×제품 이진 행렬, 제품 블록 크기, 크기 한도(GB)
    출력: CSR 제품×제품 행렬 (Bᵀ·B를 제품 블록 단위로 계산해 쌓은 것)
    """
    n_items = binary.shape[1]
    binary_t = binary.T.tocsr()          # 제품×사용자
    blocks, nnz = [], 0
    for start in range(0, n_items, block_size):
        stop = min(start + block_size, n_items)
        block = (binary_t[start:stop] @ binary).tocoo()
        off_diag = block.col != block.row + start          # 자기 자신과의 동시 등장 제거
        blocks.append(sp.csr_matrix(
            (block.data[off_diag], (block.row[off_diag], block.col[off_diag])),
            shape=(stop - start, n_items),
        ))
        nnz += blocks[-1].nnz
        check_item_matrix_size(nnz, stop, n_items, max_gb, "Co-occurrence")
    return sp.vstack(blocks, format="csr") if blocks else sp.csr_matrix((0, n_items))


def run_cooccurrence_baseline(train_df, config):
    """Co-occurrence baseline 전체 실행.

    입력: 학습 DataFrame, 설정
    출력: (추천 DataFrame, 정보 dict)
    사용자 u의 후보 i 점수 = Σ_{u가 접한 j} C[j, i]  (동시 등장 횟수 그대로 합산)
    """
    table = build_score_table(train_df, config)
    binary = build_binary_matrix(table["matrix"])
    cooc = build_cooccurrence_matrix(binary, int(config["block_size"]), config["max_item_matrix_gb"])
    purchased = build_purchased_matrix(train_df, table["user_ids"], table["item_ids"], config)
    popular_items = build_popular_items(train_df, table["item_ids"], config)
    user_rows, n_skipped = resolve_target_users(table["user_ids"], config["target_users"])
    recs = make_recommendations(binary, cooc, purchased, user_rows, table["user_ids"],
                                table["item_ids"], popular_items, config)
    info = {"binary": summarize_sparse(binary), "cooccurrence": summarize_sparse(cooc),
            "n_target_users": len(user_rows), "n_skipped_users": n_skipped}
    return recs, info
