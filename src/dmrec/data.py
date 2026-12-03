"""원본 로그 읽기, 전처리, 시간순 분할."""
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd

from .config import TEST_FILE, TRAIN_FILES, VAL_FILE

RAW_DTYPES = {
    "event_time": "string[pyarrow]",
    "event_type": "string[pyarrow]",
    "product_id": "int64",
    "category_id": "int64",
    "category_code": "string[pyarrow]",
    "brand": "string[pyarrow]",
    "price": "string[pyarrow]",
    "user_id": "int64",
    "user_session": "string[pyarrow]",
}
RAW_COLUMNS = list(RAW_DTYPES)
READ_OPTIONS = {"usecols": RAW_COLUMNS, "dtype": RAW_DTYPES, "keep_default_na": False, "na_values": [""]}

EVENT_DTYPE = pd.CategoricalDtype(categories=["view", "cart", "remove_from_cart", "purchase"])


def read_raw_month(data_path, filename):
    """월별 원본 CSV를 그대로 읽는다.

    data_path는 CSV 폴더 또는 CSV가 든 zip 파일이다. 폴더에 .csv가 없고 .csv.gz만 있으면 그것을 읽는다.
    """
    data_path = Path(data_path)
    if data_path.is_dir():
        path = data_path / filename
        if not path.is_file() and path.with_name(filename + ".gz").is_file():
            path = path.with_name(filename + ".gz")
        return pd.read_csv(path, **READ_OPTIONS)
    with ZipFile(data_path) as archive, archive.open(filename) as source:
        return pd.read_csv(source, **READ_OPTIONS)


def read_month(data_path, filename):
    """월별 원본에서 9개 필드 기준으로 중복을 제거한 뒤 공통 7개 컬럼을 반환한다."""
    df = read_raw_month(data_path, filename)

    # 원본 파일은 월별로 나뉘고 event_time도 중복 판정에 포함.
    df.drop_duplicates(subset=RAW_COLUMNS, keep="first", inplace=True)
    df.drop(columns=["category_code", "brand"], inplace=True)

    df["event_time"] = pd.to_datetime(df["event_time"], format="%Y-%m-%d %H:%M:%S UTC", utc=True)
    df["price"] = pd.to_numeric(df["price"], errors="raise")
    df["event_type"] = df["event_type"].astype(EVENT_DTYPE)

    # user_session 결측 행과 price가 0인 행동은 모두 유지
    return df


def exclude_products(df, product_ids):
    """제외 대상으로 정한 상품의 모든 행동을 제거한다."""
    keep = ~df["product_id"].isin(product_ids)
    return df.loc[keep].reset_index(drop=True)


def load_splits(data_path):
    """Train(2019년 10~12월), Val(2020년 1월), Test(2020년 2월)를 만든다.

    출력: dict(train, val, test, excluded_products)
    - 학습 기간 전체에서 상품별 최대 가격이 음수인 상품만 제외한다(0원이나 양수가 한 번이라도 있으면 유지).
    - 제외 목록은 Train에서만 정하고 Val, Test에도 똑같이 적용한다.
    """
    train = pd.concat([read_month(data_path, name) for name in TRAIN_FILES], ignore_index=True)
    max_train_price = train.groupby("product_id", sort=False)["price"].max()
    excluded = max_train_price.index[max_train_price.lt(0)]

    return {
        "train": exclude_products(train, excluded),
        "val": exclude_products(read_month(data_path, VAL_FILE), excluded),
        "test": exclude_products(read_month(data_path, TEST_FILE), excluded),
        "excluded_products": sorted(excluded.tolist()),
    }


def eval_target_users(train, val, test, config):
    """추천 대상: Val 또는 Test에 구매가 있고 Train 이력이 있는 사용자 (ID 오름차순 리스트)."""
    u_col, e_col, buy = config["user_col"], config["event_col"], config["purchase_event"]
    buyers = pd.concat([d.loc[d[e_col].eq(buy), u_col] for d in (val, test)]).unique()
    return np.intersect1d(buyers, train[u_col].unique()).tolist()
