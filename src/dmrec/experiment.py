"""통합 실험: 모든 실험 실행 → Val로 설정 선택 → Test 평가 → 결과 저장.

| 실험      | 내용 |
|-----------|------|
| 기준선    | 인기순, co-occurrence(함께 구매한 횟수 = `buy` 입력) |
| Track1-1  | 알고리즘 비교: 인기순, co-occurrence, Item-based CF, MF, 군집 모델 |
| Track1-2  | 전체 대상 vs 클러스터링: 인기순 ↔ 군집별 인기순, Item-based CF ↔ 군집별 Item-based CF |
| Track2    | 입력 신호 비교: buy, buy_cart, view_cart_buy, all(장바구니 제거 -3) |

진행 순서: Val(1월)에서 설정을 한 항목씩 바꿔 select_metric이 가장 높은 값을 고른 뒤, 고른 설정만
Test(2월)로 평가한다. 학습에는 Train(2019년 10~12월)만 사용한다.

평가 규칙
- 평가 사용자는 해당 기간 구매자 중 학습 이력이 있는 사용자이며, 모든 모델의 지표(coverage 포함)를
  같은 사용자로 계산한다.
- 정답 규칙 두 가지를 모두 저장한다: no_repurchase(학습 기간에 산 제품을 정답에서도 제외, 기본),
  all(재구매 포함. 이 제품은 추천에서 제외되므로 맞힐 수 없다).
- 전체 Recall, NDCG는 사용자별 평균이고, 인기 그룹별 Recall은 그룹의 전체 적중 수 / 전체 정답 수이다.
- fallback_ratio는 추천 칸 중 from_fallback=True(인기순으로 채움)인 비율이다.
"""
import gc
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .evaluation import build_popularity_groups, evaluate_recommendations
from .models.clustering import assign_clusters, cluster_item_cf_recs, cluster_popularity_recs
from .models.cooccurrence import run_cooccurrence_baseline
from .models.item_cf import SIMILARITY_REGISTRY, run_item_based_cf
from .models.mf import run_mf
from .models.popularity import run_popularity_baseline

RULES = ["no_repurchase", "all"]


def show(frame):
    with pd.option_context("display.width", 200, "display.max_columns", None, "display.max_rows", None):
        print(frame.to_string())


class ExperimentRunner:
    """노트북의 통합 실험 셀(X)을 옮긴 것. 실험 상태(실행 기록, 선택 결과)를 한 곳에 둔다."""

    def __init__(self, train, val, test, eval_targets, exp_config, rec_config, mf_config):
        self.train, self.val, self.test = train, val, test
        self.exp, self.rec, self.mf = exp_config, rec_config, mf_config
        self.top_k = int(rec_config["top_k"])
        self.ks = list(exp_config["ks"])
        self.primary = exp_config["primary_truth"]
        self.metric = exp_config["select_metric"]
        self.splits = ["val", "test"] if exp_config["run_test"] else ["val"]
        if max(self.ks) > self.top_k:
            raise ValueError(f"ks의 최댓값은 top_k({self.top_k}) 이하여야 합니다.")
        if self.metric not in [f"{m}@{k}" for m in ("Recall", "NDCG") for k in self.ks]:
            raise ValueError(f"select_metric은 ks에 포함된 Recall@K 또는 NDCG@K여야 합니다: {self.metric}")
        if self.primary not in RULES:
            raise ValueError(f"primary_truth는 {RULES} 중 하나여야 합니다.")

        self.U, self.I, self.E = rec_config["user_col"], rec_config["item_col"], rec_config["event_col"]
        self.BUY = rec_config["purchase_event"]
        self.targets = np.asarray(eval_targets)   # val ∪ test 구매자 중 학습 이력이 있는 사용자

        self.dir = Path(exp_config["result_dir"])
        self.cache_dir = self.dir / "cache"
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "failures.csv").unlink(missing_ok=True)   # 이전 실행의 실패 기록 제거

        U, I, E = self.U, self.I, self.E
        self.train_buy_rows = train.loc[train[E].eq(self.BUY), [U, I, "category_id"]]
        self.train_buy_pairs = self.train_buy_rows[[U, I]].drop_duplicates()
        self.train_buyers = self.train_buy_pairs[U].unique()
        self.train_items = train[I].unique()
        self.pop_groups = build_popularity_groups(train, rec_config)   # 인기/중간/비인기: Train 구매 이력 기준

        self.truths = {}
        self._build_truths()

        # 캐시가 다른 데이터에 재사용되지 않도록 하는 데이터 지문
        self.fingerprint = {
            "n_train": len(train), "train_user_sum": int(train[U].sum()), "train_item_sum": int(train[I].sum()),
            "train_events": {str(k): int(v) for k, v in train[E].value_counts().items()},
            "n_targets": len(self.targets), "target_sum": int(self.targets.sum()), "top_k": self.top_k,
            "cache_version": exp_config["cache_version"],
        }

        self.runs = {}         # case_id → 실행 정보
        self.val_rows = []     # Val 전체 실험 결과
        self.failures = []     # 실패(메모리 부족)한 실험
        self.selected = {}     # (모델, 신호) → case_id
        self.cluster_cache = {}

    # ------------------------------------------------------------------ 정답
    def _make_truth(self, split_df):
        """평가 정답을 두 규칙으로 만든다. 출력: {규칙: DataFrame[user_id, item_id]}"""
        U, I = self.U, self.I
        truth = split_df.loc[split_df[self.E].eq(self.BUY), [U, I]].drop_duplicates()
        truth = truth[truth[U].isin(self.targets)]
        flagged = truth.merge(self.train_buy_pairs, on=[U, I], how="left", indicator=True)
        new_only = flagged.loc[flagged["_merge"] == "left_only", [U, I]]
        names = {U: "user_id", I: "item_id"}
        return {"all": truth.rename(columns=names).reset_index(drop=True),
                "no_repurchase": new_only.rename(columns=names).reset_index(drop=True)}

    def _build_truths(self):
        stats = []
        for split in self.splits:
            by_rule = self._make_truth({"val": self.val, "test": self.test}[split])
            for rule, truth in by_rule.items():
                if truth.empty:
                    raise ValueError(f"{split}/{rule} 정답이 비어 있습니다.")
                self.truths[(split, rule)] = truth
                stats.append({
                    "split": split, "truth_rule": rule,
                    "n_users": truth["user_id"].nunique(),
                    "n_pairs": len(truth),
                    "n_users_with_train_purchase":
                        truth.loc[truth["user_id"].isin(self.train_buyers), "user_id"].nunique(),
                    "new_item_pair_share": float((~truth["item_id"].isin(self.train_items)).mean()),
                })
        stats = pd.DataFrame(stats)
        stats.to_csv(self.dir / "truth_stats.csv", index=False, encoding="utf-8-sig")
        show(stats)

    # ------------------------------------------------------------------ 평가와 실행
    def evaluate_case(self, recs, split, rule, users=None, with_rank_hits=False):
        """한 추천 결과를 평가한다. 대상 사용자가 없으면 None. 추천이 없는 평가 사용자가 있으면 오류."""
        truth = self.truths[(split, rule)]
        if users is not None:
            truth = truth[truth["user_id"].isin(users)]
        if truth.empty:
            return None
        eval_ids = truth["user_id"].unique()
        recs = recs[recs["user_id"].isin(eval_ids)]   # 모든 모델을 같은 사용자로 제한 (coverage 포함)
        missing = len(eval_ids) - recs["user_id"].nunique()
        if missing:
            raise ValueError(f"{split}/{rule}: 추천이 없는 평가 사용자 {missing:,}명")
        row = {"n_users": len(eval_ids),
               "fallback_ratio": float(recs["from_fallback"].astype(bool).mean())}
        for k in self.ks:
            row.update(evaluate_recommendations(recs, truth, self.pop_groups, k=k))
        if with_rank_hits:
            hits = recs.merge(truth, on=["user_id", "item_id"], how="inner")
            for low, high in [(1, 5), (6, 10), (11, 20)]:
                row[f"hits_rank_{low}_{high}"] = int(hits["rank"].between(low, high).sum())
        return row

    def run_case(self, model, signal, params, builder):
        """한 실험을 실행(또는 캐시에서 불러오기)하고 Val 지표를 기록한다. 출력: case_id (실패하면 None)"""
        key = json.dumps({"model": model, "params": params, "data": self.fingerprint},
                         sort_keys=True, default=str)
        case_id = f"{model}__{signal}__{hashlib.sha1(key.encode('utf-8')).hexdigest()[:10]}"
        if case_id in self.runs:
            return case_id
        if any(f["case_id"] == case_id for f in self.failures):
            return None

        path = self.cache_dir / f"{case_id}.pkl"
        cached = self.exp["reuse_cache"] and path.exists()
        start = time.time()
        print(f"[{model} | {signal}] {'캐시 사용' if cached else '실행'}: {params}", flush=True)
        try:
            if cached:
                recs = pd.read_pickle(path)
            else:
                recs = builder()
                tmp = path.with_suffix(".tmp")
                recs.to_pickle(tmp, compression=None)
                tmp.replace(path)
        except MemoryError as error:
            self.failures.append({"case_id": case_id, "model": model, "signal": signal,
                                  "params": json.dumps(params, default=str), "error": str(error)})
            pd.DataFrame(self.failures).to_csv(self.dir / "failures.csv", index=False, encoding="utf-8-sig")
            print("  → 메모리 한도로 실패:", error)
            gc.collect()
            return None

        self.runs[case_id] = {"model": model, "signal": signal, "params": params, "path": path, "val": {}}
        for rule in RULES:
            metrics = self.evaluate_case(recs, "val", rule)
            self.runs[case_id]["val"][rule] = metrics
            self.val_rows.append({"case_id": case_id, "model": model, "signal": signal, "truth_rule": rule,
                                  "params": json.dumps(params, sort_keys=True, default=str), **metrics})
        # 중간에 끊겨도 남도록 실험마다 저장
        pd.DataFrame(self.val_rows).to_csv(self.dir / "val_all_runs.csv", index=False, encoding="utf-8-sig")
        print(f"  → Val {self.metric} = {self.runs[case_id]['val'][self.primary][self.metric]:.6f} "
              f"({time.time() - start:.0f}s)", flush=True)
        del recs
        gc.collect()
        return case_id

    def search_best(self, base, search, run_one):
        """기본값에서 시작해 한 항목씩 Val 지표가 가장 높은 값을 고른다.
        입력: 기본 설정, [(항목, 후보값 목록)], run_one(설정)→case_id
        출력: 선택된 case_id (모두 실패하면 None). 동점이면 먼저 실행한 설정을 유지한다."""
        best_params, best_id = dict(base), run_one(dict(base))
        # 기본 설정의 인기순 대체 비율 (기본 설정이 실패하면 제한하지 않음)
        limit = np.inf
        if best_id is not None:
            limit = self.runs[best_id]["val"][self.primary]["fallback_ratio"] + self.exp["max_extra_fallback"]
        if not self.exp["run_tuning"]:
            return best_id

        def score(case_id):
            return self.runs[case_id]["val"][self.primary][self.metric]

        for name, values in search:
            stage_base = dict(best_params)
            for value in values:
                params = dict(stage_base, **{name: value})
                case_id = run_one(params)
                if case_id is None or case_id == best_id:
                    continue
                if self.runs[case_id]["val"][self.primary]["fallback_ratio"] > limit:
                    continue
                if best_id is None or score(case_id) > score(best_id):
                    best_id, best_params = case_id, params
        return best_id

    # ------------------------------------------------------------------ 모델별 추천 생성
    def signal_config(self, signal, **overrides):
        """공통 설정 사본에 해당 입력 신호와 덮어쓸 값을 적용한다."""
        return dict(self.rec, event_scores=dict(self.exp["signals"][signal]),
                    target_users=self.targets, max_item_matrix_gb=self.exp["max_item_matrix_gb"],
                    **overrides)

    def run_popularity_case(self):
        return self.run_case("popularity", "buy", {"rule": "train purchase count"},
                             lambda: run_popularity_baseline(self.train, self.targets, self.rec))

    def run_cooc_case(self, signal):
        params = {"event_scores": self.exp["signals"][signal], "score_agg": "sum"}
        return self.run_case("cooccurrence", signal, params,
                             lambda: run_cooccurrence_baseline(
                                 self.train, self.signal_config(signal, score_agg="sum"))[0])

    def run_item_cf_case(self, signal, params):
        full = {"event_scores": self.exp["signals"][signal], **params}
        return self.run_case("item_cf", signal, full,
                             lambda: run_item_based_cf(self.train, self.signal_config(signal, **params),
                                                       SIMILARITY_REGISTRY)[0])

    def run_mf_case(self, signal, params):
        mf_config = dict(self.mf, event_scores=dict(self.exp["signals"][signal]),
                         score_agg="sum", top_k=self.top_k, **params)
        return self.run_case("mf", signal, mf_config,
                             lambda: run_mf(self.train, mf_config, self.rec, self.targets)[0])

    def clusters(self, n_clusters):
        if n_clusters not in self.cluster_cache:
            self.cluster_cache[n_clusters] = assign_clusters(
                self.train_buy_rows, n_clusters, self.exp["cluster_seed"], self.U)
        return self.cluster_cache[n_clusters]

    def run_cluster_popularity_case(self, params):
        n_clusters = params["n_clusters"]
        return self.run_case("cluster_popularity", "buy", dict(params, seed=self.exp["cluster_seed"]),
                             lambda: cluster_popularity_recs(self.train, self.train_buy_rows,
                                                             self.train_buy_pairs, self.clusters(n_clusters),
                                                             self.targets, self.rec))

    def run_cluster_item_cf_case(self, signal, base_id):
        """같은 신호의 Item-based CF에서 고른 설정(유사도, 이웃 수, 합산)을 그대로 사용한다."""
        base_run = self.runs[base_id]
        n_clusters = self.exp["cluster_k_for_cf"]
        params = dict(base_run["params"], n_clusters=n_clusters, seed=self.exp["cluster_seed"])
        cf_config = self.signal_config(signal, **{k: base_run["params"][k]
                                                  for k in ("similarity", "top_n_neighbors", "score_agg")})
        return self.run_case("cluster_item_cf", signal, params,
                             lambda: cluster_item_cf_recs(self.train, cf_config, self.clusters(n_clusters),
                                                          pd.read_pickle(base_run["path"]), SIMILARITY_REGISTRY))

    # ------------------------------------------------------------------ 1단계: Val에서 실험 + 설정 선택
    def _select(self, model, signal, case_id):
        if case_id is not None:
            self.selected[(model, signal)] = case_id

    def run_selection(self):
        signals = self.exp["signals"]

        # 기준선: 인기순 (고정)
        self._select("popularity", "buy", self.run_popularity_case())

        # 기준선: co-occurrence = 함께 '구매'한 횟수 (고정). 그 밖의 입력은 확장 실험
        for signal in signals:
            if signal == "buy" or self.exp["run_cooc_extension"]:
                self._select("cooccurrence", signal, self.run_cooc_case(signal))

        # 군집별 인기순 (k 탐색)
        self._select("cluster_popularity", "buy",
                     self.search_best({"n_clusters": self.exp["cluster_k_base"]},
                                      [("n_clusters", self.exp["cluster_k_search"])],
                                      self.run_cluster_popularity_case))

        # Item-based CF (신호별 탐색)
        for signal in signals:
            self._select("item_cf", signal,
                         self.search_best(self.exp["item_cf_base"], self.exp["item_cf_search"],
                                          lambda p, s=signal: self.run_item_cf_case(s, p)))

        # Matrix Factorization (신호별 탐색)
        for signal in signals:
            self._select("mf", signal,
                         self.search_best(self.exp["mf_base"], self.exp["mf_search"],
                                          lambda p, s=signal: self.run_mf_case(s, p)))

        # 군집별 Item-based CF
        if self.exp["run_cluster_item_cf"]:
            for signal in signals:
                base_id = self.selected.get(("item_cf", signal))
                if base_id is not None:
                    self._select("cluster_item_cf", signal, self.run_cluster_item_cf_case(signal, base_id))

        self.selected_table = pd.DataFrame([
            {"model": m, "signal": s, "case_id": cid,
             "params": json.dumps(self.runs[cid]["params"], sort_keys=True, default=str),
             f"val_{self.metric}": self.runs[cid]["val"][self.primary][self.metric]}
            for (m, s), cid in self.selected.items()
        ])
        self.selected_table.to_csv(self.dir / "val_selected.csv", index=False, encoding="utf-8-sig")

    # ------------------------------------------------------------------ 2단계: 선택된 설정만 최종 평가
    def run_final(self):
        keys = ["split", "truth_rule", "user_group"]
        lift_metrics = [f"{m}@{k}" for k in self.ks for m in ("Recall", "NDCG", "Catalog Coverage")]
        groups = {
            "all_users": None,
            "has_train_purchase": self.train_buyers,                              # = 군집이 배정되는 사용자
            "no_train_purchase": np.setdiff1d(self.targets, self.train_buyers),
        }
        final_dir = self.dir / "final_recs"
        final_dir.mkdir(exist_ok=True)

        final_rows = []
        for (model, signal), case_id in self.selected.items():
            recs = pd.read_pickle(self.runs[case_id]["path"])
            recs.to_csv(final_dir / f"{model}__{signal}.csv.gz", index=False)
            for split in self.splits:
                for rule in RULES:
                    for group, users in groups.items():
                        metrics = self.evaluate_case(recs, split, rule, users=users, with_rank_hits=True)
                        if metrics is not None:
                            final_rows.append({"split": split, "truth_rule": rule, "user_group": group,
                                               "model": model, "signal": signal, **metrics})
            del recs
            gc.collect()
        final_results = pd.DataFrame(final_rows)

        # 베이스라인 대비 상승률(%)
        for base_name, base_model in [("popularity", "popularity"), ("cooc", "cooccurrence")]:
            base = final_results[(final_results["model"] == base_model) & (final_results["signal"] == "buy")]
            if base.empty:
                continue
            aligned = final_results[keys].merge(base[keys + lift_metrics], on=keys,
                                                how="left", validate="many_to_one")
            for metric in lift_metrics:
                denom = aligned[metric].to_numpy(dtype=float)
                denom = np.where(denom == 0, np.nan, denom)
                final_results[f"{metric} lift% vs {base_name}"] = (final_results[metric].to_numpy() / denom - 1) * 100
        final_results.to_csv(self.dir / "final_results.csv", index=False, encoding="utf-8-sig")
        self.final_results = final_results

        # ---- Track1-1: 알고리즘 비교 (모델마다 Val에서 가장 좋았던 신호 하나) ----
        best_signal = {}
        for (model, signal), case_id in self.selected.items():
            if model == "cooccurrence" and signal != "buy":
                continue   # co-occurrence는 평가 기준의 정의(공동 구매)를 베이스라인으로 쓴다
            value = self.runs[case_id]["val"][self.primary][self.metric]
            all_fallback = self.runs[case_id]["val"][self.primary]["fallback_ratio"] >= 1.0   # 전부 인기순이면 제외
            if not all_fallback and (model not in best_signal or value > best_signal[model][1]):
                best_signal[model] = (signal, value)
        chosen = pd.DataFrame([{"model": m, "signal": s} for m, (s, _) in best_signal.items()])
        self.track1_algorithm = final_results.merge(chosen, on=["model", "signal"])
        self.track1_algorithm.to_csv(self.dir / "track1_1_algorithm.csv", index=False, encoding="utf-8-sig")

        # ---- Track1-2: 전체 대상 vs 클러스터링 ----
        pair_frames = []
        pairs = [("popularity", "cluster_popularity", "buy")]
        pairs += [("item_cf", "cluster_item_cf", s) for s in self.exp["signals"]]
        value_columns = lift_metrics + [f"Recall@{k} ({g})" for k in self.ks
                                        for g in ("popular", "medium", "unpopular")]
        value_columns += [c for c in final_results.columns if c.startswith("hits_rank_")] + ["fallback_ratio"]
        for global_model, cluster_model, signal in pairs:
            left = final_results[(final_results["model"] == global_model) & (final_results["signal"] == signal)]
            right = final_results[(final_results["model"] == cluster_model) & (final_results["signal"] == signal)]
            if left.empty or right.empty:
                continue
            merged = left[keys + ["n_users"] + value_columns].merge(
                right[keys + value_columns], on=keys, suffixes=(" [global]", " [cluster]"), validate="one_to_one")
            for column in value_columns:
                merged[f"{column} [cluster-global]"] = merged[f"{column} [cluster]"] - merged[f"{column} [global]"]
            merged.insert(0, "signal", signal)
            merged.insert(0, "comparison", f"{cluster_model} - {global_model}")
            pair_frames.append(merged)
        self.track1_clustering = pd.concat(pair_frames, ignore_index=True) if pair_frames else pd.DataFrame()
        self.track1_clustering.to_csv(self.dir / "track1_2_clustering.csv", index=False, encoding="utf-8-sig")

        # ---- Track2: 입력 신호 비교 (구매만 대비 차이) ----
        track2 = final_results[final_results["model"].isin(
            ["cooccurrence", "item_cf", "mf", "cluster_item_cf"])].copy()
        buy_only = track2[track2["signal"] == "buy"]
        aligned = track2[keys + ["model"]].merge(
            buy_only[keys + ["model"] + lift_metrics], on=keys + ["model"], how="left", validate="many_to_one")
        for metric in lift_metrics:
            track2[f"{metric} diff vs buy"] = track2[metric].to_numpy() - aligned[metric].to_numpy()
        track2.to_csv(self.dir / "track2_signals.csv", index=False, encoding="utf-8-sig")
        self.track2_signals = track2

        with open(self.dir / "settings.json", "w", encoding="utf-8") as file:
            json.dump({
                "EXP_CONFIG": self.exp, "data_fingerprint": self.fingerprint,
                "selected": {f"{m}__{s}": self.runs[c]["params"] for (m, s), c in self.selected.items()},
                "track1_1_signal_per_model": {m: s for m, (s, _) in best_signal.items()},
                "n_failures": len(self.failures),
            }, file, ensure_ascii=False, indent=2, default=str)

    # ------------------------------------------------------------------ 요약 출력
    def print_summary(self):
        split = self.splits[-1]
        k = int(self.metric.split("@")[1])
        columns = ["model", "signal", "n_users", "fallback_ratio", f"Recall@{k}", f"NDCG@{k}",
                   f"Catalog Coverage@{k}", f"Recall@{k} (popular)",
                   f"Recall@{k} (medium)", f"Recall@{k} (unpopular)", f"NDCG@{k} lift% vs popularity"]

        def primary_view(frame):
            return frame[(frame["split"] == split) & (frame["truth_rule"] == self.primary)]

        print(f"\n=== Val에서 선택한 설정 ({self.metric}, 정답 규칙 {self.primary}) ===")
        show(self.selected_table[["model", "signal", f"val_{self.metric}", "params"]])
        print(f"\n=== Track1-1 알고리즘 비교 [{split}, 전체 평가 사용자] ===")
        view = primary_view(self.track1_algorithm)
        show(view[view["user_group"] == "all_users"][columns].round(5))
        if len(self.track1_clustering):
            print(f"\n=== Track1-2 클러스터링 비교 [{split}] (cluster - global) ===")
            show(primary_view(self.track1_clustering)[
                ["comparison", "signal", "user_group", "n_users", f"Recall@{k} [cluster-global]",
                 f"NDCG@{k} [cluster-global]", f"Catalog Coverage@{k} [cluster-global]"]].round(5))
        print(f"\n=== Track2 입력 신호 비교 [{split}] ===")
        show(primary_view(self.track2_signals).sort_values(["user_group", "model", "signal"])[
            ["user_group", "model", "signal", "n_users", "fallback_ratio", f"Recall@{k}", f"NDCG@{k}",
             f"NDCG@{k} diff vs buy"]].round(5))
        if self.failures:
            print(f"\n실패한 실험 {len(self.failures)}건 (failures.csv 확인)")
            show(pd.DataFrame(self.failures)[["model", "signal", "error"]])
        print("\n저장 폴더:", self.dir.resolve())
        print(sorted(p.name for p in self.dir.iterdir()))

    def run_all(self):
        self.run_selection()
        self.run_final()
        self.print_summary()
