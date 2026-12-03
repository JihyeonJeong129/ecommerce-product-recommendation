"""모든 실험을 실행하고 results/에 결과를 저장한다.

사용법 (저장소 루트에서):
    python scripts/run_experiments.py
    python scripts/run_experiments.py --data-dir /path/to/rees46-cosmetics --result-dir results

결과 파일
    truth_stats.csv        평가 대상과 정답 통계
    val_all_runs.csv       모든 설정의 Val 결과
    val_selected.csv       Val에서 고른 설정
    final_results.csv      고른 설정의 Val·Test 전체 지표와 기준선 대비 상승률
    track1_1_algorithm.csv / track1_2_clustering.csv / track2_signals.csv   트랙별 비교표
    settings.json          실행 설정, 데이터 지문, 선택 결과
    final_recs/            고른 설정의 추천 목록 (git에는 올리지 않음)
    cache/                 실험별 추천 결과. 중간에 끊겨도 이어서 실행한다 (git에는 올리지 않음)
"""
import argparse
import copy
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dmrec.config import DEFAULT_DATA_DIR, DEFAULT_RESULT_DIR, EXP_CONFIG, MF_CONFIG, REC_CONFIG  # noqa: E402
from dmrec.data import eval_target_users, load_splits  # noqa: E402
from dmrec.experiment import ExperimentRunner  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR,
                        help=f"월별 원본 CSV(또는 .csv.gz) 폴더 또는 zip 파일 (기본: {DEFAULT_DATA_DIR})")
    parser.add_argument("--result-dir", type=Path, default=DEFAULT_RESULT_DIR,
                        help=f"결과 저장 폴더 (기본: {DEFAULT_RESULT_DIR})")
    parser.add_argument("--no-cache", action="store_true",
                        help="cache/에 저장된 추천 결과를 쓰지 않고 모든 실험을 다시 계산한다")
    args = parser.parse_args()

    exp_config = copy.deepcopy(EXP_CONFIG)
    exp_config["result_dir"] = str(args.result_dir.resolve())
    exp_config["reuse_cache"] = not args.no_cache

    start = time.time()
    splits = load_splits(args.data_dir)
    train, val, test = splits["train"], splits["val"], splits["test"]
    print(f"제외 상품 {len(splits['excluded_products']):,}개: {splits['excluded_products']}")
    print(f"train (2019년 10~12월): {len(train):,}행")
    print(f"val   (2020년 1월):     {len(val):,}행")
    print(f"test  (2020년 2월):     {len(test):,}행")

    targets = eval_target_users(train, val, test, REC_CONFIG)
    rec_config = dict(REC_CONFIG, target_users=targets)
    runner = ExperimentRunner(train, val, test, targets, exp_config, rec_config, dict(MF_CONFIG))
    runner.run_all()
    print(f"\n전체 실행 시간: {(time.time() - start) / 60:.1f}분")


if __name__ == "__main__":
    main()
