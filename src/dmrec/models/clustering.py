"""k-means 사용자 클러스터링과 군집 기반 추천 (Track1-2).

- 사용자 표현: Train 구매의 카테고리별 구매 비율(구매 횟수 / 그 사용자의 전체 구매 횟수)
- 군집: scikit-learn MiniBatchKMeans
- 군집별 인기순: 같은 군집 사용자의 구매 횟수로 순위를 정한다.
- 군집별 Item-based CF: 제품 유사도를 같은 군집 사용자만으로 계산한다.
"""
import numpy as np
import pandas as pd
import scipy.sparse as sp
from sklearn.cluster import MiniBatchKMeans
from sklearn.preprocessing import normalize

from ..common import (build_popular_items, build_purchased_matrix, build_score_table,
                      fill_with_popular, make_recommendations, resolve_target_users)
from .item_cf import build_item_similarity, get_similarity_function


def assign_clusters(train_buy_rows, n_clusters, seed, user_col):
    """구매자의 카테고리 구매 비율로 MiniBatchKMeans 군집을 만든다.

    입력: Train 구매 행 DataFrame[user, item, category_id], 군집 수, seed, 사용자 컬럼명
    출력: Series(사용자 ID → 군집 번호). Train 구매가 없는 사용자는 포함되지 않는다.
    """
    buys = train_buy_rows.dropna(subset=["category_id"])
    rows, ids = pd.factorize(buys[user_col], sort=True)
    cols, categories = pd.factorize(buys["category_id"], sort=True)
    counts = sp.csr_matrix((np.ones(len(buys), dtype=np.float32), (rows, cols)),
                           shape=(len(ids), len(categories)))
    model = MiniBatchKMeans(n_clusters=n_clusters, random_state=seed, batch_size=4096, n_init=5)
    labels = model.fit_predict(normalize(counts, norm="l1", axis=1))
    return pd.Series(labels, index=pd.Index(ids))


def cluster_popularity_recs(train, train_buy_rows, train_buy_pairs, clusters, target_users, config):
    """군집별 구매 인기순. 군집이 없거나 군집 순위로 다 채우지 못하면 전체 인기순으로 채운다.

    입력: Train, Train 구매 행, Train 구매 (사용자, 제품) 쌍, 군집 Series, 추천 대상 사용자 ID, 설정
    출력: DataFrame[user_id, item_id, rank, score, from_fallback]
    """
    U, I, top_k = config["user_col"], config["item_col"], int(config["top_k"])
    catalog = np.sort(train[I].unique())
    global_order = build_popular_items(train, catalog, config)
    buys = train_buy_rows[[U, I]].assign(cluster=train_buy_rows[U].map(clusters)).dropna(subset=["cluster"])
    counts = (buys.groupby(["cluster", I]).size().rename("count").reset_index()
              .sort_values(["cluster", "count", I], ascending=[True, False, True]))
    rankings = {c: (g[I].to_numpy(), dict(zip(g[I], g["count"])))
                for c, g in counts.groupby("cluster", sort=False)}
    seen = (train_buy_pairs[train_buy_pairs[U].isin(target_users)]
            .groupby(U)[I].unique().to_dict())
    cluster_of = clusters.to_dict()
    empty = catalog[:0]
    out = []
    for uid in target_users:
        bought = seen.get(uid, empty)
        order, score_of = rankings.get(cluster_of.get(uid), (empty, {}))
        primary = fill_with_popular(empty, bought, order, top_k)
        extra = fill_with_popular(primary, bought, global_order, top_k)
        out.extend((uid, item, rank, score_of[item], False) for rank, item in enumerate(primary, 1))
        out.extend((uid, item, rank, np.nan, True) for rank, item in enumerate(extra, len(primary) + 1))
    return pd.DataFrame(out, columns=["user_id", "item_id", "rank", "score", "from_fallback"])


def cluster_item_cf_recs(train, config, clusters, global_recs, registry):
    """군집별 Item-based CF: 제품 유사도를 같은 군집 사용자만으로 계산한다.

    점수 표, 유사도 방법, 이웃 수, 기구매 제외, 인기순 대체는 전체 Item-based CF와 같다.
    군집이 없는 사용자(Train 구매 없음)는 전체 Item-based CF의 추천(global_recs)을 그대로 쓴다.
    """
    similarity_fn = get_similarity_function(config["similarity"], registry)
    table = build_score_table(train, config)
    matrix, user_ids, item_ids = table["matrix"], table["user_ids"], table["item_ids"]
    purchased = build_purchased_matrix(train, user_ids, item_ids, config)
    popular = build_popular_items(train, item_ids, config)
    target_rows, _ = resolve_target_users(user_ids, config["target_users"])
    cluster_of_row = clusters.reindex(user_ids).to_numpy(dtype=float)
    n_items = len(item_ids)

    unassigned_ids = user_ids[target_rows[np.isnan(cluster_of_row[target_rows])]]
    parts = [global_recs[global_recs["user_id"].isin(unassigned_ids)]]
    for cluster in np.unique(cluster_of_row[~np.isnan(cluster_of_row)]):
        members = np.flatnonzero(cluster_of_row == cluster)
        rows = np.intersect1d(target_rows, members)
        if not len(rows):
            continue
        sub = matrix[members]
        active = np.flatnonzero(sub.getnnz(axis=0))   # 군집 안에서 신호가 있는 제품만 계산(결과는 같음)
        sim = sp.csr_matrix((n_items, n_items))
        if len(active):
            local = build_item_similarity(sub[:, active].tocsr(), similarity_fn, config["top_n_neighbors"],
                                          int(config["block_size"]), config["max_item_matrix_gb"]).tocoo()
            sim = sp.csr_matrix((local.data, (active[local.row], active[local.col])), shape=(n_items, n_items))
        parts.append(make_recommendations(matrix, sim.T.tocsr(), purchased, rows, user_ids,
                                          item_ids, popular, config))
    parts = [p for p in parts if len(p)]
    return (pd.concat(parts, ignore_index=True)
            .sort_values(["user_id", "rank"], kind="mergesort").reset_index(drop=True))
