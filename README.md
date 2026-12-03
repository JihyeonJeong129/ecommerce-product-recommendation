# 행동 로그 기반 제품 추천: Item-based CF, Matrix Factorization, k-means 클러스터링의 비교

SCE331 데이터마이닝 팀 프로젝트 (G13)

화장품 온라인 상점의 사용자 행동 로그(조회, 장바구니 담기, 장바구니 제거, 구매)로 **다음 달에 구매할 제품**을 추천한다. 2019년 10~12월을 Train, 2020년 1월을 Val, 2020년 2월을 Test로 나누고, 세 가지 수업 알고리즘(Item-based CF, 편향을 포함한 정규화 MF, k-means)을 두 기준선(인기순, Item co-occurrence)과 비교한다.

| 연구 질문 | 비교 |
|---|---|
| Track1-1 | 추천 알고리즘이 달라지면 지표가 얼마나 달라지는가 |
| Track1-2 | 사용자 클러스터링을 쓰면 전체 사용자 대상 모델보다 나아지는가 |
| Track2 | 구매만 쓸 때와 장바구니·조회·장바구니 제거까지 쓸 때 지표가 어떻게 달라지는가 |

## 팀

| 이름 | 담당 |
|---|---|
| 황준서 | Item-based CF, co-occurrence 기준선, 실험 결과 분석, 보고서 작성 |
| 신동하 | Matrix Factorization, 인기순 기준선 |
| 정지현 | 데이터 전처리, k-means 클러스터링 기반 추천 |

## 저장소 구조

```
.
├── README.md
├── requirements.txt
├── .gitignore
├── data/
│   └── README.md
├── scripts/
│   ├── download_data.py
│   ├── describe_data.py
│   ├── run_experiments.py
│   └── make_figures.py
├── src/
│   └── dmrec/
│       ├── __init__.py
│       ├── config.py
│       ├── data.py
│       ├── common.py
│       ├── evaluation.py
│       ├── experiment.py
│       └── models/
│           ├── __init__.py
│           ├── popularity.py
│           ├── cooccurrence.py
│           ├── item_cf.py
│           ├── mf.py
│           └── clustering.py
├── results/
│   ├── data_summary.csv
│   ├── truth_stats.csv
│   ├── val_all_runs.csv
│   ├── val_selected.csv
│   ├── final_results.csv
│   ├── track1_1_algorithm.csv
│   ├── track1_2_clustering.csv
│   ├── track2_signals.csv
│   └── settings.json
└── figures/
    ├── fig1_pipeline.png
    ├── fig2_algorithm.png
    ├── fig3_popularity_group.png
    └── fig4_behavior.png
```

| 경로 | 역할 |
|---|---|
| `data/` | 원본 CSV를 두는 폴더. 원본은 저장소에 포함하지 않는다(`data/README.md` 참고). |
| `scripts/download_data.py` | 원본 데이터 내려받기 |
| `scripts/describe_data.py` | 원본·전처리 후 기술 통계 (보고서 표 1) |
| `scripts/run_experiments.py` | 전체 실험: Val 설정 탐색 → Test 평가 → `results/` 저장 |
| `scripts/make_figures.py` | `results/`의 CSV로 보고서 그림 1~4를 `figures/`에 저장 |
| `src/dmrec/config.py` | 경로, 이벤트 점수, 탐색 범위, seed 등 모든 실험 설정 |
| `src/dmrec/data.py` | 원본 읽기, 중복 제거, 음수 가격 상품 제외, 시간순 분할 |
| `src/dmrec/common.py` | 사용자×제품 점수 표, 구매 표, 인기순 대체, 상위 K 추천 목록 |
| `src/dmrec/evaluation.py` | 평가 지표 계산 (Recall, NDCG, Catalog Coverage, 인기 그룹별 Recall) |
| `src/dmrec/experiment.py` | 설정 탐색, 캐시, 최종 평가, 트랙별 비교표 생성 |
| `src/dmrec/models/` | 추천 모델 5종 (아래 "추천 모델" 표 참고) |
| `results/` | 보고서 수치의 원본 CSV (아래 "보고서 표·그림과 결과 파일" 표 참고) |
| `figures/` | 보고서 그림 |

`run_experiments.py`를 실행하면 `results/cache/`(실험별 추천 결과)와 `results/final_recs/`(선택된 설정의 추천 목록)도 생기지만, 용량이 커서 저장소에는 올리지 않는다(`.gitignore`).

## 환경

보고서 결과는 Linux(CPU 8코어, RAM 30GB) 서버에서 Python 3.11.15로 만들었다. GPU는 쓰지 않는다.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

## 데이터

- 출처: M. Kechinov, "eCommerce events history in cosmetics shop," Kaggle, 2020. <https://www.kaggle.com/datasets/mkechinov/ecommerce-events-history-in-cosmetics-shop> (원 제공처: REES46 Marketing Platform, <https://rees46.com/>). 접근일: 2026-11-19.
- 형식: 월별 CSV 5개(2019-10 ~ 2020-02), 전체 20,692,840행 × 9열 (`event_time, event_type, product_id, category_id, category_code, brand, price, user_id, user_session`).
- 라이선스: 데이터셋 페이지 표기 "Data files © Original Authors". 출처를 밝히는 조건으로 교육 목적 사용이 허용됨.

내려받기 (저장소 루트에서, `data/rees46-cosmetics/`에 저장):

```bash
python scripts/download_data.py --extract
```

`download_data.py`는 REES46가 공개한 월별 원본(`https://data.rees46.com/datasets/cosmetics`)을 받는다. 이렇게 받은 CSV 5개는 Kaggle `archive.zip` 안의 파일과 바이트 단위로 같음을 확인했다. Kaggle의 `archive.zip`을 쓸 때는 압축을 풀어 같은 폴더에 두거나 `--data-dir archive.zip`으로 zip을 직접 넘긴다.

## 실행 방법

저장소 루트에서 아래 순서로 실행한다.

```bash
python scripts/describe_data.py      # (선택) 데이터 기술 통계 → results/data_summary.csv
python scripts/run_experiments.py    # 전체 실험 → results/*.csv, settings.json
python scripts/make_figures.py       # 보고서 그림 → figures/*.png
```

- 데이터가 다른 곳에 있으면 `--data-dir 경로`, 결과를 다른 곳에 저장하려면 `--result-dir 경로`를 붙인다.
- `run_experiments.py`는 69개 설정을 실행하며 약 2시간이 걸린다. 각 설정의 추천 결과를 `results/cache/`에 저장하므로 중간에 멈춰도 다시 실행하면 이어서 진행한다. 처음부터 다시 계산하려면 `--no-cache`를 붙인다.
- 그림의 한글 글꼴은 Malgun Gothic → NanumGothic → Noto Sans CJK KR → AppleGothic 순서로 찾는다. 다른 글꼴은 `--font "글꼴 이름"`으로 지정한다. 저장소의 `figures/`는 Linux에서 나눔고딕(NanumGothic, SIL OFL)으로 만들었다. 나눔고딕은 `~/.local/share/fonts/`에 TTF를 넣고 `~/.cache/matplotlib/fontlist-*.json`을 지우면 인식된다.

## 방법 요약

### 전처리 (`src/dmrec/data.py`)

1. 9개 필드가 모두 같은 완전 중복 행을 월별로 제거한다.
2. Train 기간의 최대 가격이 음수인 상품 5개를 모든 기간에서 제외한다(제외 목록은 Train에서만 결정).
3. `category_code`, `brand` 컬럼은 결측이 많아(각각 약 98%, 42%) 사용하지 않는다. `user_session` 결측 행과 가격 0원 행은 유지한다.
4. 시간순 분할: Train 2019-10~12 (11,627,645행), Val 2020-01, Test 2020-02.

### 추천 모델

| 구분 | 모델 | 파일 | 핵심 |
|---|---|---|---|
| 기준선 | 인기순 | `models/popularity.py` | Train 구매 횟수 순 |
| 기준선 | Item co-occurrence | `models/cooccurrence.py` | 함께 접한 사용자 수 C = BᵀB를 그대로 합산 |
| 알고리즘 1 | Item-based CF | `models/item_cf.py` | cosine / jaccard / centered cosine 유사도, 상위 N 이웃, score(u,i) = Σ_j s(i,j)·r(u,j) |
| 알고리즘 2 | Matrix Factorization | `models/mf.py` | r̂ = μ + b_u + b_i + p_u·q_i, L2 정규화, negative sampling, 미니배치 SGD |
| 알고리즘 3 | k-means 클러스터링 | `models/clustering.py` | 카테고리 구매 비율로 MiniBatchKMeans 군집 → 군집별 인기순, 군집별 Item CF |

모든 모델이 같은 사용자×제품 점수 표(`common.py`)를 입력으로 쓰고, Train에서 이미 구매한 제품은 추천하지 않으며, 추천이 K개보다 적으면 인기순으로 채운다(`from_fallback=True`).

### 실험 설계와 평가 (`src/dmrec/experiment.py`, `src/dmrec/evaluation.py`)

- 입력 신호(이벤트 점수 view / cart / remove / purchase): `buy`(0/0/0/5), `buy_cart`(0/3/0/5), `view_cart_buy`(1/3/0/5), `all`(1/3/−3/5).
- 설정 선택: Val의 NDCG@20으로 한 항목씩 탐색한다(Item CF: 유사도 → 이웃 수 → 합산 방식, MF: λ_f → 요인 수 → 음성 비율, 군집 수 k). 고른 설정만 Test에서 한 번 평가한다. 탐색 범위는 `config.py`의 `EXP_CONFIG`에 있다.
- 정답: 평가 기간에 구매한 (사용자, 제품) 쌍. 기본 규칙 `no_repurchase`는 Train에서 이미 산 제품을 정답에서 뺀다. 재구매를 포함한 `all` 규칙의 결과도 함께 저장한다.
- 지표: Recall@K, NDCG@K, Catalog Coverage@K (K = 5, 10, 20), 인기·중간·비인기 그룹별 Recall@K. 사용자 그룹(전체 / Train 구매 이력 있음 / 없음)별로도 저장한다.
- 재현성: MF와 k-means의 seed는 42로 고정하고, 동점은 제품 ID 오름차순으로 정한다.

## 보고서 표·그림과 결과 파일

| 보고서 | 결과 파일 | 만드는 명령 |
|---|---|---|
| 표 1 월별 원본 데이터의 규모 | `results/data_summary.csv` | `describe_data.py` |
| 표 2 평가 사용자와 정답 규모 | `results/truth_stats.csv` | `run_experiments.py` |
| 표 3 탐색 범위와 선택된 설정 | `results/val_all_runs.csv`, `results/val_selected.csv` | `run_experiments.py` |
| 표 4, 그림 2, 그림 3 알고리즘 비교 | `results/track1_1_algorithm.csv` | `run_experiments.py`, `make_figures.py` |
| 표 5 군집 모델 − 전체 모델 | `results/track1_2_clustering.csv` | `run_experiments.py` |
| 표 6, 그림 4 행동 조합별 성능 | `results/track2_signals.csv` | `run_experiments.py`, `make_figures.py` |
| 그림 1 전체 파이프라인 | `figures/fig1_pipeline.png` | `make_figures.py` |
| 전체 지표 (사용자 그룹별, K별, 상승률) | `results/final_results.csv` | `run_experiments.py` |
| 실행 설정, 데이터 지문, 선택 결과 | `results/settings.json` | `run_experiments.py` |

## 직접 작성한 코드와 외부 코드

- `src/`와 `scripts/`의 코드는 모두 팀이 작성했다(아래 AI 사용 공개 참고). 다른 저장소에서 가져온 코드는 없다.
- 직접 구현: 점수 표, co-occurrence, Item-based CF(유사도 3종과 이웃 선택), MF 학습(SGD)과 추천, 평가 지표, 실험·선택 절차.
- 라이브러리 사용: k-means는 scikit-learn `MiniBatchKMeans` [Sculley, WWW 2010], 희소 행렬 연산은 SciPy, 데이터 처리는 pandas·NumPy, 그림은 Matplotlib.

## 참고문헌

1. M. Kechinov, "eCommerce events history in cosmetics shop," Kaggle dataset, 2020.
2. B. Sarwar, G. Karypis, J. Konstan, and J. Riedl, "Item-based collaborative filtering recommendation algorithms," WWW, 2001.
3. Y. Koren, R. Bell, and C. Volinsky, "Matrix factorization techniques for recommender systems," Computer, 42(8), 2009.
4. Y. Hu, Y. Koren, and C. Volinsky, "Collaborative filtering for implicit feedback datasets," ICDM, 2008.
5. D. Sculley, "Web-scale k-means clustering," WWW, 2010.
6. J. Leskovec, A. Rajaraman, and J. D. Ullman, Mining of Massive Datasets, 3rd ed., 2020.
7. F. Pedregosa et al., "Scikit-learn: Machine learning in Python," JMLR, 12, 2011.

전체 목록은 보고서의 References를 따른다.

## AI 사용 공개

- 2026-11-19 ~ 2026-12-02: Anthropic Claude(Claude Sonnet 5.5)를 Colab 노트북의 추천 모델 구현과 통합 실험 코드 작성, 보고서 초안·결과 해석 초안·참고문헌 초안 작성에 사용했다.
- 2026-12-03: Anthropic Claude(Claude Sonnet 5.5)를 노트북 코드를 이 저장소의 `.py` 구조(`src/`, `scripts/`)로 옮기고 README를 작성하는 데 사용했다. 옮긴 코드가 노트북과 같은 결과를 내는지 원래 노트북의 실험 결과와 비교해 확인했다.
- 보고서의 수치는 `results/`의 CSV와 대조했다. 제출한 작업에 대한 책임은 팀에 있다.
