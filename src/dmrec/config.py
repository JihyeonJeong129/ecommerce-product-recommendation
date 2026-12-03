"""경로와 실험 설정.

보고서의 모든 결과는 이 파일의 값으로 만들었다. 값을 바꾸면 결과가 달라진다.
"""
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[2]
DEFAULT_DATA_DIR = REPO_DIR / "data" / "rees46-cosmetics"   # 월별 원본 CSV 5개
DEFAULT_RESULT_DIR = REPO_DIR / "results"
DEFAULT_FIGURE_DIR = REPO_DIR / "figures"

# 시간순 분할: Train 3개월 / Val 1개월 / Test 1개월
TRAIN_FILES = ("2019-Oct.csv", "2019-Nov.csv", "2019-Dec.csv")
VAL_FILE = "2020-Jan.csv"
TEST_FILE = "2020-Feb.csv"
ALL_FILES = TRAIN_FILES + (VAL_FILE, TEST_FILE)

# 공통 설정: 점수 표, 추천 목록, Co-occurrence, Item-based CF
REC_CONFIG = {
    # 컬럼명 매핑
    "user_col": "user_id",
    "item_col": "product_id",
    "event_col": "event_type",
    "purchase_event": "purchase",    # 구매 이벤트 값: 이미 구매한 제품 제외, 인기순 대체에 사용

    # 이벤트별 점수. 음수도 허용한다. 실험에서는 EXP_CONFIG["signals"]로 덮어쓴다.
    "event_scores": {"view": 1, "cart": 3, "remove_from_cart": 0, "purchase": 5},
    # 같은 (사용자, 제품) 쌍에 이벤트가 여러 개일 때 합치는 방법: "sum" 또는 "max".
    # 집계 후 0 이하인 쌍은 상호작용이 없는 것으로 보고 점수 표에서 뺀다.
    "score_agg": "sum",

    # Item-based CF 제품 쌍 유사도: "cosine" / "jaccard" / "centered_cosine"
    "similarity": "cosine",

    "top_k": 20,                   # 사용자당 추천 개수
    "top_n_neighbors": 50,         # Item-based CF: 제품마다 남길 유사 제품 수. None이면 제한 없음
    "block_size": 500,             # 제품×제품 행렬을 한 번에 계산할 제품 블록 크기 (결과는 같고 메모리만 달라짐)
    "target_users": None,          # 추천할 사용자 ID 목록. 실행 시 평가 대상 사용자로 채운다
    "user_chunk_size": 500,        # 추천 점수를 한 번에 계산할 사용자 묶음 크기
    "max_item_matrix_gb": 30.0,    # 제품×제품 희소 행렬 추정 크기 한도(GB)
}

# Matrix Factorization 기본 설정. 탐색 항목은 EXP_CONFIG["mf_search"]에서 덮어쓴다.
MF_CONFIG = {
    "event_scores": dict(REC_CONFIG["event_scores"]),
    "score_agg": REC_CONFIG["score_agg"],
    "target": "log1p",        # 목표값 변환: "log1p"(점수 크기 압축) 또는 "raw"
    "n_factors": 32,          # 잠재 요인 차원 k
    "reg_factor": 0.05,       # λ_f: p_u, q_i 정규화
    "reg_bias": 0.01,         # λ_b: b_u, b_i 정규화
    "neg_ratio": 3,           # 관측 쌍 1개당 음성 쌍 수
    "lr": 0.2,                # 학습률
    "epochs": 6,
    "batch_size": 20000,
    "init_std": 0.1,          # p_u, q_i 초기값 표준편차
    "seed": 42,
    "top_k": int(REC_CONFIG["top_k"]),
    "user_chunk_size": 1000,  # 추천 점수를 한 번에 계산할 사용자 수
}

# 통합 실험 설정: Val에서 설정 선택 → Test 1회 평가
EXP_CONFIG = {
    "result_dir": str(DEFAULT_RESULT_DIR),
    "ks": [5, 10, 20],                  # 보고할 K (top_k 이하)
    "select_metric": "NDCG@20",         # Val에서 설정을 고르는 지표
    # 정답 규칙: "no_repurchase"(학습 기간에 산 제품은 정답에서도 제외) / "all"(재구매 포함)
    # 두 규칙의 결과를 모두 저장하고, 설정 선택과 요약표에는 아래 규칙을 쓴다.
    "primary_truth": "no_repurchase",
    "run_tuning": True,                 # False면 각 모델의 기본 설정만 실행
    "run_test": True,                   # Val에서 고른 설정만 Test(2월)로 평가
    "run_cooc_extension": True,         # co-occurrence를 구매 외 입력으로도 실행(확장 실험)
    "run_cluster_item_cf": True,        # Track1-2: 군집별 Item-based CF
    "reuse_cache": True,                # 같은 설정의 추천 결과가 cache/에 있으면 다시 계산하지 않음
    "cache_version": 1,                 # 모델 코드나 전처리를 바꾸면 이 값을 올린다
    "max_item_matrix_gb": 30.0,         # 제품×제품 행렬 한도. 넘으면 그 실험만 실패로 기록
    # 인기순으로 채운 비율이 기본 설정보다 이 값 넘게 크면 선택 후보에서 제외
    # (유사도가 거의 0이 되어 사실상 인기순이 된 설정이 선택되는 것을 막는다)
    "max_extra_fallback": 0.2,

    # Track2: 입력 신호(이벤트 점수). 감점(-3)은 sum 집계에서만 효과가 있다.
    "signals": {
        "buy":           {"view": 0, "cart": 0, "remove_from_cart": 0,  "purchase": 5},
        "buy_cart":      {"view": 0, "cart": 3, "remove_from_cart": 0,  "purchase": 5},
        "view_cart_buy": {"view": 1, "cart": 3, "remove_from_cart": 0,  "purchase": 5},
        "all":           {"view": 1, "cart": 3, "remove_from_cart": -3, "purchase": 5},
    },

    # Item-based CF: 기본값에서 시작해 한 항목씩 순서대로 고른다
    "item_cf_base": {"similarity": "cosine", "top_n_neighbors": 50, "score_agg": "sum"},
    "item_cf_search": [
        ("similarity", ["cosine", "jaccard", "centered_cosine"]),
        ("top_n_neighbors", [20, 50, 100, 200]),
        ("score_agg", ["sum", "max"]),
    ],

    # Matrix Factorization: 같은 방식. 나머지 값은 MF_CONFIG를 따른다
    "mf_base": {"n_factors": 32, "reg_factor": 0.05, "neg_ratio": 3, "epochs": 6},
    "mf_search": [
        ("reg_factor", [0.05, 0.1, 0.2]),
        ("n_factors", [16, 32, 64]),
        ("neg_ratio", [1, 3, 5]),
    ],

    # k-means 클러스터링
    "cluster_k_base": 10,
    "cluster_k_search": [5, 10, 20, 30],  # 군집별 인기순의 k 탐색
    "cluster_k_for_cf": 10,               # 군집별 Item-based CF의 k (고정)
    "cluster_seed": 42,
}
