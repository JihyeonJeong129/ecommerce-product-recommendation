#!/usr/bin/env python3
"""REES46 화장품 쇼핑몰의 월별 원본 데이터를 받습니다 (Python 3.8 이상)."""

import argparse
import gzip
import http.client
from contextlib import contextmanager
from pathlib import Path
import shutil
import sys
import tempfile
import time
from urllib.error import URLError
from urllib.request import urlopen
import zlib


BASE_URL = "https://data.rees46.com/datasets/cosmetics"
MONTHS = {
    "2019-10": "2019-Oct",
    "2019-11": "2019-Nov",
    "2019-12": "2019-Dec",
    "2020-01": "2020-Jan",
    "2020-02": "2020-Feb",
}
HEADER = b"event_time,event_type,product_id,category_id,category_code,brand,price,user_id,user_session"
BLOCK_SIZE = 1024 * 1024
CORRUPT = (gzip.BadGzipFile, EOFError, zlib.error, ValueError)


@contextmanager
def staging_path(target):
    # 최종 파일과 같은 디렉터리에 써야 검증 후 한 번에 교체할 수 있습니다.
    with tempfile.NamedTemporaryFile(dir=target.parent, prefix=target.name + ".", suffix=".part",
                                     delete=False) as handle:
        temp = Path(handle.name)
    try:
        yield temp
    finally:
        temp.unlink(missing_ok=True)


def verify(archive, month):
    with gzip.open(archive, "rb") as stream:
        if stream.readline(1024).rstrip(b"\r\n") != HEADER:
            raise ValueError("예상한 CSV 열 구성이 아닙니다.")
        if not stream.readline(4096).startswith((month + "-").encode("ascii")):
            raise ValueError("첫 데이터 행의 월이 일치하지 않습니다.")
        while stream.read(BLOCK_SIZE):
            pass  # 끝까지 읽으면 gzip이 데이터 무결성과 잘림 여부를 검사합니다.


def download(month, folder):
    archive = folder / (MONTHS[month] + ".csv.gz")
    if archive.is_file():
        try:
            verify(archive, month)
            print("[기존 파일 사용]", archive, flush=True)
            return archive
        except CORRUPT:
            print("[손상된 파일 다시 받기]", archive, flush=True)

    for attempt in range(1, 4):
        try:
            print(f"[다운로드 {attempt}/3] {archive.name}", flush=True)
            with staging_path(archive) as temp:
                with urlopen(f"{BASE_URL}/{archive.name}", timeout=90) as response, temp.open("wb") as out:
                    shutil.copyfileobj(response, out, BLOCK_SIZE)
                verify(temp, month)
                temp.replace(archive)
            return archive
        except (URLError, TimeoutError, ConnectionError, http.client.HTTPException, *CORRUPT) as exc:
            if attempt == 3:
                raise RuntimeError(f"{archive.name} 다운로드 실패: {exc}") from exc
            print(f"[재시도] {exc}", file=sys.stderr, flush=True)
            time.sleep(2 ** attempt)


def main(argv=()):
    """노트북에서 main(["--extract"])로 호출하면 전체 기간의 CSV도 저장합니다."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-o", "--output-dir", type=Path, default=Path("data/rees46-cosmetics"),
                        help="저장 폴더 (기본값: ./data/rees46-cosmetics)")
    parser.add_argument("--months", choices=MONTHS, nargs="+", default=list(MONTHS),
                        help="내려받을 월. 생략하면 전체 5개월을 받습니다.")
    parser.add_argument("--extract", action="store_true", help="압축 원본과 함께 .csv 파일도 저장합니다.")
    args = parser.parse_args(argv)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    for month in dict.fromkeys(args.months):
        archive = download(month, args.output_dir)
        if args.extract:
            csv_path = archive.with_suffix("")
            with staging_path(csv_path) as temp:
                with gzip.open(archive, "rb") as source, temp.open("wb") as out:
                    shutil.copyfileobj(source, out, BLOCK_SIZE)
                temp.replace(csv_path)
            print("[CSV 저장]", csv_path, flush=True)
    print("[완료]", args.output_dir.resolve(), flush=True)


# 파일로 실행할 때만 CLI 인자를 읽습니다. 노트북에 붙여넣으면 함수만 정의합니다.
if __name__ == "__main__" and "__file__" in globals():
    try:
        main(sys.argv[1:])
    except (OSError, RuntimeError) as error:
        sys.exit(str(error))

