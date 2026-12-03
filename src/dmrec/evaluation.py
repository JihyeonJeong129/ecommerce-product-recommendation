"""평가 지표: Recall@K, NDCG@K, Catalog Coverage@K, 인기 그룹별 Recall@K."""
import numpy as np
import pandas as pd


def build_popularity_groups(train_df, config):
    """Train 데이터의 구매 이력을 바탕으로 제품을 인기/중간/비인기 그룹으로 분류합니다.
    - 인기 (Popular): 누적 구매 횟수 상위 20%
    - 중간 (Medium): 누적 구매 횟수 상위 20% ~ 60%
    - 비인기 (Unpopular): 그 외 제품
    """
    u_col, i_col, e_col = config["user_col"], config["item_col"], config["event_col"]
    purchase_event = config["purchase_event"]

    # 전체 상품 목록 정의
    all_items = train_df[i_col].unique()

    # 상품별 구매 횟수 계산
    purchases = train_df[train_df[e_col] == purchase_event]
    purchase_counts = purchases[i_col].value_counts().reindex(all_items, fill_value=0)

    # 정렬 및 누적 비율 계산
    df_counts = purchase_counts.reset_index(name='count')
    # 구매 횟수가 같으면 제품 ID 오름차순 (그룹 경계가 항상 같게 결정되도록)
    df_counts = df_counts.sort_values(by=['count', i_col], ascending=[False, True], kind='mergesort').reset_index(drop=True)
    df_counts['cum_ratio'] = (df_counts.index + 1) / len(df_counts)

    # 그룹핑 규칙 적용
    def assign_group(row):
        if row['cum_ratio'] <= 0.2 and row['count'] > 0:
            return 'popular'
        elif row['cum_ratio'] <= 0.6 and row['count'] > 0:
            return 'medium'
        else:
            return 'unpopular'

    df_counts['group'] = df_counts.apply(assign_group, axis=1)
    return dict(zip(df_counts[i_col], df_counts['group']))

def evaluate_recommendations(recs_df, truth_df, pop_groups, k=10):
    """추천 결과를 실제 구매 정답(truth_df) 데이터와 비교하여 평가지표를 계산합니다.

    지표:
    - Recall@K: 실제 구매한 제품 중 상위 K개 추천 리스트에 들어간 비율의 평균
    - NDCG@K: 맞힌 제품의 위치 순위에 가중치를 부여한 지표
    - Catalog Coverage@K: 추천 목록 상위 K개에 한번이라도 포함된 고유 상품 비율
    - Group Recall@K: 인기군(Popular), 중간군(Medium), 비인기군(Unpopular) 제품별 개별 Recall@K
    """
    # 1. 상위 K개 추천 결과 필터링
    #    평가 사용자의 추천만 남긴다: 모델마다 추천 대상이 달라도 coverage를 같은 사용자 집단으로 비교
    recs_k = recs_df[(recs_df['rank'] <= k) & recs_df['user_id'].isin(truth_df['user_id'].unique())]
    recs_k = recs_k.sort_values(['user_id', 'rank'], kind='mergesort')

    # 2. 정답 데이터 그룹핑 (user_id별 구매한 상품 집합)
    truth_grouped = truth_df.groupby('user_id')['item_id'].apply(set).to_dict()
    eval_users = list(truth_grouped.keys())

    # 3. 사용자별 개별 지표 계산
    rec_grouped = recs_k.groupby('user_id')['item_id'].apply(list).to_dict()

    recalls = []
    ndcgs = []

    # 그룹별 성능 기록용
    group_hits = {'popular': 0, 'medium': 0, 'unpopular': 0}
    group_totals = {'popular': 0, 'medium': 0, 'unpopular': 0}

    for uid in eval_users:
        actual_items = truth_grouped[uid]
        predicted_items = rec_grouped.get(uid, [])

        # 실제 구매 상품들에 대한 인기 그룹 집계
        for item in actual_items:
            grp = pop_groups.get(item, 'unpopular')
            group_totals[grp] += 1
            if item in predicted_items[:k]:
                group_hits[grp] += 1

        # Recall@K
        hits = [item for item in predicted_items if item in actual_items]
        recall = len(hits) / len(actual_items) if len(actual_items) > 0 else 0
        recalls.append(recall)

        # NDCG@K
        dcg = 0.0
        for idx, item in enumerate(predicted_items):
            if item in actual_items:
                dcg += 1.0 / np.log2(idx + 2)

        idcg = sum([1.0 / np.log2(i + 2) for i in range(min(len(actual_items), k))])
        ndcg = dcg / idcg if idcg > 0 else 0.0
        ndcgs.append(ndcg)

    # Catalog Coverage@K 계산
    unique_rec_items = set(recs_k['item_id'].unique())
    all_catalog_items = set(pop_groups.keys())
    coverage = len(unique_rec_items & all_catalog_items) / len(all_catalog_items) if len(all_catalog_items) > 0 else 0

    # 그룹별 Recall@K 계산
    group_recalls = {}
    for grp in ['popular', 'medium', 'unpopular']:
        total = group_totals[grp]
        group_recalls[f'Recall@{k} ({grp})'] = group_hits[grp] / total if total > 0 else 0.0

    metrics = {
        f'Recall@{k}': np.mean(recalls),
        f'NDCG@{k}': np.mean(ndcgs),
        f'Catalog Coverage@{k}': coverage,
        **group_recalls
    }

    return metrics
