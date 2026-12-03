"""모든 추천 모델이 함께 쓰는 처리: 점수 표, 구매 표, 인기순 대체 목록, 추천 목록."""
import numpy as np
import pandas as pd
import scipy.sparse as sp


def build_score_table(train_df, config):
    """학습 로그를 사용자×제품 점수 표로 만든다.

    입력: 학습 DataFrame, 설정(REC_CONFIG)
    출력: dict(matrix=CSR 점수 행렬, user_ids=행 번호→사용자 ID, item_ids=열 번호→제품 ID)
    - 사용자, 제품 인덱스는 학습 데이터에 나온 모든 사용자, 제품을 ID 오름차순으로 만든다.
      (열 번호 순서 = 제품 ID 오름차순이므로 동점 처리에 열 번호를 그대로 쓸 수 있다.)
    - 이벤트 점수를 (사용자, 제품) 쌍마다 sum 또는 max로 합치고, 0 이하인 쌍은 표에서 뺀다.
      이벤트의 시간 순서는 고려하지 않는다.
    """
    user_col, item_col, event_col = config["user_col"], config["item_col"], config["event_col"]
    event_scores = config["event_scores"]
    agg = config["score_agg"]
    if agg not in ("sum", "max"):
        raise ValueError(f"score_agg는 'sum' 또는 'max'여야 합니다: {agg!r}")

    # 이벤트 값 → 점수 (설정에 없는 값이 있으면 오류)
    event_codes, event_values = pd.factorize(train_df[event_col])
    unknown = [value for value in event_values if value not in event_scores]
    if (event_codes < 0).any():
        unknown.append("<결측값>")
    if unknown:
        raise ValueError(
            f"설정(event_scores)에 없는 이벤트 값이 데이터에 있습니다: {unknown}. "
            f"현재 설정된 값: {list(event_scores)}"
        )
    value_scores = np.array([event_scores[value] for value in event_values], dtype=np.float64)
    row_scores = value_scores[event_codes]

    user_codes, user_ids = pd.factorize(train_df[user_col], sort=True)
    item_codes, item_ids = pd.factorize(train_df[item_col], sort=True)
    if (user_codes < 0).any() or (item_codes < 0).any():
        raise ValueError("사용자 또는 제품 ID에 결측값이 있습니다.")

    # (사용자, 제품) 쌍마다 한 칸이 되도록 집계
    pairs = pd.DataFrame({
        "u": user_codes.astype(np.int32),
        "i": item_codes.astype(np.int32),
        "s": row_scores,
    })
    pair_scores = pairs.groupby(["u", "i"], sort=False)["s"].agg(agg)
    pair_scores = pair_scores[pair_scores > 0]   # 0 이하 = 상호작용 없음

    matrix = sp.csr_matrix(
        (
            pair_scores.to_numpy(dtype=np.float64),
            (pair_scores.index.get_level_values("u").to_numpy(),
             pair_scores.index.get_level_values("i").to_numpy()),
        ),
        shape=(len(user_ids), len(item_ids)),
    )
    matrix.sort_indices()
    return {"matrix": matrix, "user_ids": np.asarray(user_ids), "item_ids": np.asarray(item_ids)}


def build_purchased_matrix(train_df, user_ids, item_ids, config):
    """사용자×제품 '이미 구매함' 이진 행렬(CSR)을 만든다.

    입력: 학습 DataFrame, 행 번호→사용자 ID, 열 번호→제품 ID, 설정
    출력: CSR 행렬 (구매한 칸 = 1)
    """
    is_purchase = (train_df[config["event_col"]] == config["purchase_event"]).to_numpy()
    rows = pd.Index(user_ids).get_indexer(train_df.loc[is_purchase, config["user_col"]])
    cols = pd.Index(item_ids).get_indexer(train_df.loc[is_purchase, config["item_col"]])
    purchased = sp.csr_matrix(
        (np.ones(len(rows), dtype=np.float64), (rows, cols)),
        shape=(len(user_ids), len(item_ids)),
    )
    purchased.data[:] = 1.0   # 같은 제품을 여러 번 산 경우도 1
    purchased.sort_indices()
    return purchased


def build_popular_items(train_df, item_ids, config):
    """인기순 대체 목록: 학습 기간 구매 횟수 내림차순, 동점은 제품 ID 오름차순.

    입력: 학습 DataFrame, 후보 제품 ID 배열, 설정
    출력: 제품 ID 배열(인기 순서). 구매가 없는 제품은 끝에 ID 오름차순으로 붙는다.
    ※ 다른 팀원의 인기순 baseline과 규칙을 맞춰야 하므로 이 함수만 교체할 수 있게 독립시켰다.
    """
    is_purchase = (train_df[config["event_col"]] == config["purchase_event"]).to_numpy()
    counts = (
        train_df.loc[is_purchase, config["item_col"]]
        .value_counts()
        .reindex(item_ids, fill_value=0)
        .to_numpy()
    )
    ranking = pd.DataFrame({"item_id": item_ids, "n_purchase": counts})
    ranking = ranking.sort_values(["n_purchase", "item_id"], ascending=[False, True], kind="mergesort")
    return ranking["item_id"].to_numpy()


def resolve_target_users(user_ids, target_users):
    """추천할 사용자의 행 번호를 구한다. 학습 이력이 없는 사용자는 건너뛴다.

    입력: 행 번호→사용자 ID, 대상 사용자 ID 목록(None이면 전체)
    출력: (행 번호 배열(오름차순), 건너뛴 사용자 수)
    """
    if target_users is None:
        return np.arange(len(user_ids)), 0
    targets = pd.unique(np.asarray(list(target_users)))
    rows = pd.Index(user_ids).get_indexer(targets)
    return np.sort(rows[rows >= 0]), int((rows < 0).sum())


def select_top_items(cols, vals, purchased_cols, top_k):
    """한 사용자의 후보 중 상위 top_k개를 고른다.

    입력: 후보 열 번호, 후보 점수, 이미 구매한 열 번호, top_k
    출력: (열 번호, 점수) — 점수 내림차순, 동점은 열 번호(=제품 ID) 오름차순
    - 점수가 양수이고 구매하지 않은 후보만 점수 기반 추천으로 본다.
    """
    keep = vals > 0
    if purchased_cols.size:
        keep &= ~np.isin(cols, purchased_cols)
    cols, vals = cols[keep], vals[keep]
    if vals.size > top_k:
        # top_k번째 점수 이상만 남긴 뒤 정렬 (동점은 아래 정렬에서 결정적으로 처리)
        kth = np.partition(vals, vals.size - top_k)[vals.size - top_k]
        mask = vals >= kth
        cols, vals = cols[mask], vals[mask]
    order = np.lexsort((cols, -vals))[:top_k]
    return cols[order], vals[order]


def fill_with_popular(chosen_cols, purchased_cols, popular_cols, top_k):
    """점수 기반 추천이 top_k보다 적을 때 빈자리를 인기순으로 채운다.

    입력: 이미 고른 열 번호, 구매한 열 번호, 인기 순서 열 번호, top_k
    출력: 채울 열 번호 배열 (중복 없음, 구매한 제품 제외)
    """
    need = top_k - len(chosen_cols)
    if need <= 0:
        return popular_cols[:0]
    excluded = np.concatenate([chosen_cols, purchased_cols])
    pool = popular_cols[: need + len(excluded)]
    pool = pool[~np.isin(pool, excluded)]
    return pool[:need]


def make_recommendations(user_item, item_item, purchased, user_rows, user_ids, item_ids,
                         popular_items, config):
    """추천 점수 행렬(= user_item @ item_item)로 사용자별 상위 top_k 추천 목록을 만든다.

    입력: 사용자×제품 행렬, 제품×제품 행렬, 구매 이진 행렬, 대상 사용자 행 번호,
          행/열 번호→ID 배열, 인기 순서 제품 ID, 설정
    출력: DataFrame[user_id, item_id, rank, score, from_fallback] (사용자, 순위 순 정렬)
    - 추천 점수는 사용자 묶음(user_chunk_size) 단위로만 계산해 사용자×제품 전체를 만들지 않는다.
    - 이미 구매한 제품 제외 → 양수 점수 상위 top_k → 부족하면 인기순으로 채움(score=NaN).
    """
    top_k, chunk_size = int(config["top_k"]), int(config["user_chunk_size"])
    user_item, item_item, purchased = user_item.tocsr(), item_item.tocsr(), purchased.tocsr()
    popular_cols = pd.Index(item_ids).get_indexer(popular_items)
    popular_cols = popular_cols[popular_cols >= 0]

    parts = []
    for start in range(0, len(user_rows), chunk_size):
        rows = user_rows[start:start + chunk_size]
        scores = (user_item[rows] @ item_item).tocsr()
        n_max = len(rows) * top_k
        out_row = np.empty(n_max, dtype=np.int64)
        out_col = np.empty(n_max, dtype=np.int64)
        out_rank = np.empty(n_max, dtype=np.int64)
        out_score = np.empty(n_max, dtype=np.float64)
        out_fb = np.empty(n_max, dtype=bool)
        pos = 0
        for k, row in enumerate(rows):
            lo, hi = scores.indptr[k], scores.indptr[k + 1]
            bought = purchased.indices[purchased.indptr[row]:purchased.indptr[row + 1]]
            top_cols, top_vals = select_top_items(scores.indices[lo:hi], scores.data[lo:hi], bought, top_k)
            fb_cols = fill_with_popular(top_cols, bought, popular_cols, top_k)
            n_top, n_all = len(top_cols), len(top_cols) + len(fb_cols)
            out_row[pos:pos + n_all] = row
            out_col[pos:pos + n_top] = top_cols
            out_col[pos + n_top:pos + n_all] = fb_cols
            out_rank[pos:pos + n_all] = np.arange(1, n_all + 1)
            out_score[pos:pos + n_top] = top_vals
            out_score[pos + n_top:pos + n_all] = np.nan
            out_fb[pos:pos + n_top] = False
            out_fb[pos + n_top:pos + n_all] = True
            pos += n_all
        parts.append(pd.DataFrame({
            "user_id": user_ids[out_row[:pos]],
            "item_id": item_ids[out_col[:pos]],
            "rank": out_rank[:pos],
            "score": out_score[:pos],
            "from_fallback": out_fb[:pos],
        }))

    columns = ["user_id", "item_id", "rank", "score", "from_fallback"]
    if not parts:
        return pd.DataFrame(columns=columns)
    result = pd.concat(parts, ignore_index=True)
    return result.sort_values(["user_id", "rank"], kind="mergesort").reset_index(drop=True)[columns]


def check_item_matrix_size(nnz_so_far, done_items, n_items, max_gb, label):
    """블록 단위로 쌓는 제품×제품 희소 행렬의 최종 크기를 추정하고, 한도를 넘으면 오류를 낸다.

    입력: 지금까지의 0 아닌 칸 수, 처리한 제품 수, 전체 제품 수, 한도(GB, None이면 검사 안 함), 이름
    출력: 추정 크기(GB)
    ※ 크기를 줄이는 처리(이웃 제한 등)는 하지 않는다. 한도를 넘으면 사용자에게 알리고 멈춘다.
    """
    est_nnz = nnz_so_far * n_items / max(done_items, 1)
    est_gb = est_nnz * (8 + (8 if est_nnz > 2**31 else 4)) / 1e9   # 값(float64) + 열 인덱스
    if max_gb is not None and est_gb > max_gb:
        raise MemoryError(
            f"{label} 제품×제품 행렬의 추정 크기가 {est_gb:.1f} GB(0 아닌 칸 약 {est_nnz:,.0f}개, "
            f"제품 {n_items:,}개 중 {done_items:,}개 처리 시점 추정)로 한도 {max_gb} GB를 넘습니다. "
            "임의로 줄이지 않았습니다. REC_CONFIG['max_item_matrix_gb']를 올리거나 설정을 다시 정하세요."
        )
    return est_gb


def summarize_sparse(matrix):
    """희소 행렬의 크기 요약 문자열을 만든다. 입력: 희소 행렬 / 출력: 문자열"""
    n_bytes = matrix.data.nbytes + matrix.indices.nbytes + matrix.indptr.nbytes
    return f"{matrix.shape[0]:,} × {matrix.shape[1]:,}, 0 아닌 칸 {matrix.nnz:,}개, 약 {n_bytes / 1e9:.2f} GB"
