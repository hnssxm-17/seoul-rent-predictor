"""
모델 생성 코드: 서울 월세 예측 회귀 모델

실행:  python rent_model.py
결과:  models/rent_model.joblib  (파이프라인 + 앱에서 쓸 참고 정보)
       models/metrics.json       (알고리즘 비교표, 튜닝 결과, 최종 성능)
"""
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (GradientBoostingRegressor, HistGradientBoostingRegressor,
                              RandomForestRegressor)
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, KFold, cross_validate, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from rent_features import (CATEGORICAL, HOUSE_TYPES, INPUT_COLUMNS, NUMERIC, SEOUL_GU,
                           TARGET, RentPerAreaEncoder, add_basic_features, clean, load_raw)

SEED = 42
COMPARE_SAMPLE = 60_000   # 알고리즘 비교용 표본 (5개 모델 × 3-fold를 노트북에서도 돌리기 위해)
TUNE_SAMPLE = 100_000     # GridSearchCV용 표본
os.makedirs("models", exist_ok=True)


def make_pipeline(regressor):
    """특성 공학 → 인코딩/스케일링 → 회귀 모델을 하나로 묶는다."""
    encode = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ("num", StandardScaler(), NUMERIC),
    ])
    return Pipeline([
        ("basic", FunctionTransformer(add_basic_features)),
        ("area_price", RentPerAreaEncoder()),
        ("encode", encode),
        ("model", regressor),
    ])


CANDIDATES = {
    "LinearRegression": LinearRegression(),
    "Ridge": Ridge(alpha=1.0),
    "RandomForest": RandomForestRegressor(n_estimators=100, min_samples_leaf=5,
                                          n_jobs=-1, random_state=SEED),
    "GradientBoosting": GradientBoostingRegressor(n_estimators=200, max_depth=5,
                                                  random_state=SEED),
    "HistGradientBoosting": HistGradientBoostingRegressor(max_iter=300, random_state=SEED),
}

PARAM_GRIDS = {
    "HistGradientBoosting": {
        "model__learning_rate": [0.05, 0.1],
        "model__max_iter": [500, 1000],
        "model__max_leaf_nodes": [31, 63, 127],
    },
    "RandomForest": {
        "model__n_estimators": [100, 200],
        "model__min_samples_leaf": [2, 5, 10],
        "model__max_features": [0.5, 1.0],
    },
    "GradientBoosting": {
        "model__n_estimators": [200, 400],
        "model__max_depth": [4, 6],
        "model__learning_rate": [0.05, 0.1],
    },
    "Ridge": {"model__alpha": [0.1, 1, 10, 100]},
}


def main():
    t0 = time.time()
    print("[1] 데이터 읽기")
    raw = load_raw("data")
    df, clean_log = clean(raw)
    del raw
    for step, n in clean_log:
        print(f"  {step:<16} {n:>10,}행")

    X, y = df[INPUT_COLUMNS], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=SEED)
    print(f"  학습 {len(X_train):,}행 / 테스트 {len(X_test):,}행")

    print("\n[2] 알고리즘 비교 (표본 %d행, 3-fold 교차검증)" % COMPARE_SAMPLE)
    Xs = X_train.sample(COMPARE_SAMPLE, random_state=SEED)
    ys = y_train.loc[Xs.index]
    cv = KFold(n_splits=3, shuffle=True, random_state=SEED)
    comparison = []
    for name, reg in CANDIDATES.items():
        s = time.time()
        res = cross_validate(make_pipeline(reg), Xs, ys, cv=cv, n_jobs=1,
                             scoring={"r2": "r2", "mae": "neg_mean_absolute_error"})
        row = {"model": name,
               "cv_r2_mean": round(float(res["test_r2"].mean()), 4),
               "cv_r2_std": round(float(res["test_r2"].std()), 4),
               "cv_mae_mean": round(float(-res["test_mae"].mean()), 2),
               "seconds": round(time.time() - s, 1)}
        comparison.append(row)
        print(f"  {name:<22} R²={row['cv_r2_mean']:.4f} (±{row['cv_r2_std']:.4f})  "
              f"MAE={row['cv_mae_mean']:.2f}만원  {row['seconds']}s")

    best_name = max(comparison, key=lambda r: r["cv_r2_mean"])["model"]
    print(f"  → 최고 성능: {best_name}")

    print(f"\n[3] GridSearchCV로 {best_name} 튜닝 (표본 {TUNE_SAMPLE:,}행)")
    Xt = X_train.sample(min(TUNE_SAMPLE, len(X_train)), random_state=SEED + 1)
    yt = y_train.loc[Xt.index]
    grid = GridSearchCV(make_pipeline(CANDIDATES[best_name]), PARAM_GRIDS.get(best_name, {}),
                        cv=cv, scoring="r2", n_jobs=1, verbose=1)
    grid.fit(Xt, yt)
    best_params = {k.replace("model__", ""): v for k, v in grid.best_params_.items()}
    print(f"  최적 파라미터: {best_params}  (CV R²={grid.best_score_:.4f})")

    print(f"\n[4] 전체 학습 데이터({len(X_train):,}행)로 최종 학습")
    final = make_pipeline(CANDIDATES[best_name]).set_params(**grid.best_params_)
    final.fit(X_train, y_train)
    pred = final.predict(X_test)
    r2, mae = r2_score(y_test, pred), mean_absolute_error(y_test, pred)
    pct_err = np.abs(y_test.values - pred) / np.maximum(pred, 1)
    mdape = float(np.median(pct_err) * 100)
    print(f"  테스트 R²={r2:.4f}  MAE={mae:.2f}만원  오차율 중앙값={mdape:.1f}%")
    print("  목표(정확도 80% = R² 0.80 이상):", "달성" if r2 >= 0.8 else "미달")

    # 주택유형별 성능 (보고서용)
    by_type = {}
    for t in HOUSE_TYPES:
        m = (X_test["house_type"] == t).values
        by_type[t] = {"n": int(m.sum()), "r2": round(float(r2_score(y_test[m], pred[m])), 4),
                      "mae": round(float(mean_absolute_error(y_test[m], pred[m])), 2)}

    # 앱에서 쓸 참고 정보: 기본 계약 시점, 공정가 판정 기준, 자치구별 통계
    latest = df.sort_values(["contract_year", "contract_month"]).iloc[-1]
    recent = df[df["contract_year"] == df["contract_year"].max() - 1]
    gu_stats = (recent.assign(rpm=recent["rent"] / recent["area_m2"])
                .groupby("gu").agg(median_rent=("rent", "median"),
                                   median_rent_per_m2=("rpm", "median"),
                                   n=("rent", "size")).round(2).to_dict("index"))
    fair_band = max(10.0, round(mdape))  # 모델의 일반적인 오차보다 작은 차이는 '적정'으로 본다

    bundle = {
        "pipeline": final,
        "model_name": best_name,
        "best_params": best_params,
        "test_r2": r2,
        "test_mae": mae,
        "fair_band_pct": fair_band,
        "default_year": int(latest["contract_year"]),
        "default_month": int(latest["contract_month"]),
        "gu_list": SEOUL_GU,
        "house_types": HOUSE_TYPES,
        "gu_stats_last_full_year": gu_stats,
        "stats_year": int(df["contract_year"].max() - 1),
    }
    joblib.dump(bundle, "models/rent_model.joblib", compress=3)

    metrics = {
        "cleaning_log": clean_log,
        "train_rows": len(X_train), "test_rows": len(X_test),
        "comparison": comparison,
        "tuning": {"model": best_name, "best_params": best_params,
                   "cv_r2": round(float(grid.best_score_), 4),
                   "grid_size": len(grid.cv_results_["params"])},
        "final_test": {"r2": round(r2, 4), "mae": round(mae, 2), "mdape_pct": round(mdape, 1)},
        "by_house_type": by_type,
        "fair_band_pct": fair_band,
        "total_seconds": round(time.time() - t0),
    }
    with open("models/metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=2, default=str)
    print(f"\n저장 완료: models/rent_model.joblib, models/metrics.json "
          f"({metrics['total_seconds']}초)")


if __name__ == "__main__":
    main()
