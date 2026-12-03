"""인기순 기준선: 학습 기간 구매 횟수 내림차순(동점은 제품 ID 오름차순), 기구매 제품 제외."""
import numpy as np
import pandas as pd

from ..common import build_popular_items, fill_with_popular


def run_popularity_baseline(train_df, users, config):
    """학습 기간 구매 인기순 추천.

    입력: 학습 DataFrame, 추천할 사용자 ID 배열, 설정(REC_CONFIG)
    출력: 추천 DataFrame[user_id, item_id, rank, score, from_fallback]
    """
    top_k = int(config["top_k"])
    u_col, i_col, e_col = config["user_col"], config["item_col"], config["event_col"]
    catalog = np.sort(train_df[i_col].unique())
    order = build_popular_items(train_df, catalog, config)
    buys = train_df.loc[train_df[e_col].eq(config["purchase_event"]), [u_col, i_col]]
    counts = buys[i_col].value_counts()
    seen_by_user = buys.loc[buys[u_col].isin(users)].groupby(u_col)[i_col].unique().to_dict()
    empty = catalog[:0]
    rows = []
    for uid in users:
        picks = fill_with_popular(empty, seen_by_user.get(uid, empty), order, top_k)
        rows.extend((uid, item, rank, int(counts.get(item, 0)), False)
                    for rank, item in enumerate(picks, start=1))
    return pd.DataFrame(rows, columns=["user_id", "item_id", "rank", "score", "from_fallback"])
