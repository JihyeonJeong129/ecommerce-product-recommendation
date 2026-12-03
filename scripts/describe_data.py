"""원본 데이터와 전처리 결과의 기술 통계를 출력하고 results/data_summary.csv로 저장한다.

사용법 (저장소 루트에서):
    python scripts/describe_data.py [--data-dir DATA_DIR] [--result-dir results]

출력
- 월별 원본: 행 수, 이벤트 유형별 건수, 사용자·제품·세션 수, 컬럼별 결측 비율, 완전 중복 행 수
- 전처리 후: Train/Val/Test 행 수, 사용자·제품 수, 이벤트 유형별 건수, 제외 상품
"""
import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dmrec.config import ALL_FILES, DEFAULT_DATA_DIR, DEFAULT_RESULT_DIR  # noqa: E402
from dmrec.data import RAW_COLUMNS, load_splits, read_raw_month  # noqa: E402

EVENTS = ["view", "cart", "remove_from_cart", "purchase"]


def describe_raw(data_dir):
    rows = []
    for name in ALL_FILES:
        df = read_raw_month(data_dir, name)
        counts = df["event_type"].value_counts()
        row = {"stage": "raw", "name": name, "n_rows": len(df),
               "n_users": df["user_id"].nunique(), "n_products": df["product_id"].nunique(),
               "n_sessions": df["user_session"].nunique(),
               "n_exact_duplicates": int(df.duplicated(subset=RAW_COLUMNS).sum()),
               "n_negative_price_rows": int((pd.to_numeric(df["price"]) < 0).sum())}
        row.update({f"n_{e}": int(counts.get(e, 0)) for e in EVENTS})
        row.update({f"missing%_{c}": round(100 * df[c].isna().mean(), 2)
                    for c in ("category_code", "brand", "user_session")})
        rows.append(row)
        print(f"{name}: {len(df):,}행 읽음", flush=True)
        del df
    return rows


def describe_splits(data_dir):
    splits = load_splits(data_dir)
    rows = []
    for name in ("train", "val", "test"):
        df = splits[name]
        counts = df["event_type"].value_counts()
        row = {"stage": "preprocessed", "name": name, "n_rows": len(df),
               "n_users": df["user_id"].nunique(), "n_products": df["product_id"].nunique(),
               "n_sessions": df["user_session"].nunique()}
        row.update({f"n_{e}": int(counts.get(e, 0)) for e in EVENTS})
        rows.append(row)
    print(f"제외 상품 {len(splits['excluded_products'])}개: {splits['excluded_products']}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--result-dir", type=Path, default=DEFAULT_RESULT_DIR)
    args = parser.parse_args()

    summary = pd.DataFrame(describe_raw(args.data_dir) + describe_splits(args.data_dir))
    args.result_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(args.result_dir / "data_summary.csv", index=False, encoding="utf-8-sig")
    with pd.option_context("display.width", 200, "display.max_columns", None):
        print(summary.set_index(["stage", "name"]).T.to_string())


if __name__ == "__main__":
    main()
