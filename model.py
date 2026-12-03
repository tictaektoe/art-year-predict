"""미술관 소장 작품 제작 연도 예측 모델 생성 코드 (모델 생성용).

실행: python model.py
결과: artwork_model.joblib (학습된 모델), artists.json (학습에 사용한 작가 목록),
      metrics.json (성능 지표), report_assets/*.png (그래프)
데이터 출처: Tate 미술관 소장품 데이터 (TidyTuesday 2021-01-12, artwork.csv)
"""
import json
import os
import time
import warnings

import joblib
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import GridSearchCV, GroupShuffleSplit, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, TargetEncoder
from sklearn.tree import DecisionTreeRegressor

warnings.filterwarnings("ignore", category=FutureWarning)

RANDOM_STATE = 42
DATA_PATH = "artwork.csv"
MODEL_PATH = "artwork_model.joblib"
FEATURES = ["artist", "medium_group", "width_cm", "height_cm", "acquisitionYear"]
TARGET = "year"

# 매체 문구(영문)에서 키워드를 찾아 11개 그룹으로 분류 (위에서부터 먼저 맞는 규칙 적용)
MEDIUM_RULES = [
    ("video", "영상"), ("digital", "영상"), ("film", "영상"),
    ("photograph", "사진"),
    ("screenprint", "판화"), ("lithograph", "판화"), ("etching", "판화"), ("woodcut", "판화"),
    ("engraving", "판화"), ("aquatint", "판화"), ("mezzotint", "판화"), ("intaglio", "판화"), ("print", "판화"),
    ("acrylic", "아크릴"), ("oil", "유화"), ("watercolour", "수채"), ("gouache", "구아슈"),
    ("bronze", "조각"), ("marble", "조각"), ("plaster", "조각"), ("stone", "조각"), ("steel", "조각"), ("wood", "조각"),
    ("graphite", "드로잉"), ("chalk", "드로잉"), ("pencil", "드로잉"), ("charcoal", "드로잉"),
    ("crayon", "드로잉"), ("pastel", "드로잉"), ("ink", "드로잉"), ("pen", "드로잉"),
]
MEDIUM_GROUPS = ["유화", "아크릴", "수채", "구아슈", "드로잉", "판화", "사진", "조각", "영상", "기타"]

plt.rcParams["axes.unicode_minus"] = False
for font in ["Malgun Gothic", "AppleGothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans KR"]:
    from matplotlib import font_manager
    if any(font in f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = font
        break


def medium_group(text):
    text = str(text).lower()
    for keyword, group in MEDIUM_RULES:
        if keyword in text:
            return group
    return "기타"


def load_and_clean():
    df = pd.read_csv(DATA_PATH, na_values=["NA"])
    info = {"raw_rows": len(df)}
    # 1) 터너 유증(Turner Bequest) 컬렉션은 전체의 약 57%를 차지해 한 작가에 쏠려 있으므로 제외
    n_turner = int(df["artist"].str.contains("Turner, Joseph", na=False).sum())
    df = df[~df["artist"].str.contains("Turner, Joseph", na=False)]
    info["turner_removed"] = n_turner
    # 2) 단위가 mm 인 작품만 사용 (치수 기록이 있는 작품은 모두 mm)
    df = df[df["units"] == "mm"]
    # 3) 목표(제작 연도)와 입력 항목에 결측이 있는 행 제거
    df = df.dropna(subset=["year", "medium", "acquisitionYear", "width", "height", "artist"])
    info["after_dropna"] = len(df)
    # 4) 비정상 치수 제거 (0 이하 또는 10m 초과)
    df = df[(df["width"] > 0) & (df["height"] > 0) & (df["width"] <= 10000) & (df["height"] <= 10000)]
    info["after_size_filter"] = len(df)
    df = df.copy()
    df["medium_group"] = df["medium"].map(medium_group)
    df["width_cm"] = df["width"] / 10
    df["height_cm"] = df["height"] / 10
    info["missing_values"] = int(df[FEATURES + [TARGET]].isna().sum().sum())
    info["n_artists"] = int(df["artist"].nunique())
    return df.reset_index(drop=True), info


def make_eda_plots(df):
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    ax[0].hist(df["year"], bins=50, color="#4C72B0")
    ax[0].set_title("제작 연도 분포")
    ax[0].set_xlabel("year")
    order = df.groupby("medium_group")["year"].median().sort_values().index
    ax[1].boxplot([df.loc[df["medium_group"] == g, "year"] for g in order], showfliers=False)
    ax[1].set_xticks(range(1, len(order) + 1))
    ax[1].set_xticklabels(order)
    ax[1].set_title("매체별 제작 연도")
    ax[1].tick_params(axis="x", rotation=40)
    ax[2].scatter(df["acquisitionYear"], df["year"], s=2, alpha=0.25, color="#C44E52")
    ax[2].set_title("소장 연도와 제작 연도")
    ax[2].set_xlabel("acquisitionYear")
    ax[2].set_ylabel("year")
    plt.tight_layout()
    plt.savefig("report_assets/eda_overview.png", dpi=130)
    plt.close()


def build_pipeline(regressor, dense=True):
    pre = ColumnTransformer(
        [
            # 작가: 작가별 평균 제작 연도로 바꿔 사용 (작가마다 활동 시기가 다르므로)
            ("artist", TargetEncoder(target_type="continuous", random_state=RANDOM_STATE), ["artist"]),
            ("medium", OneHotEncoder(handle_unknown="ignore", sparse_output=False), ["medium_group"]),
        ],
        remainder="passthrough",  # width_cm, height_cm, acquisitionYear
    )
    return Pipeline([("pre", pre), ("model", regressor)])


def main():
    os.makedirs("report_assets", exist_ok=True)
    df, info = load_and_clean()
    print("데이터 정제:", info)
    make_eda_plots(df)

    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=RANDOM_STATE)

    candidates = {
        "LinearRegression": LinearRegression(),
        "DecisionTree": DecisionTreeRegressor(max_depth=12, random_state=RANDOM_STATE),
        "RandomForest": RandomForestRegressor(n_estimators=100, min_samples_leaf=3, n_jobs=-1, random_state=RANDOM_STATE),
        "HistGradientBoosting": HistGradientBoostingRegressor(random_state=RANDOM_STATE),
    }
    results = {}
    for name, reg in candidates.items():
        pipe = build_pipeline(reg)
        t0 = time.time()
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        results[name] = {
            "R2": round(float(r2_score(y_test, pred)), 4),
            "MAE": round(float(mean_absolute_error(y_test, pred)), 1),
            "fit_sec": round(time.time() - t0, 1),
        }
        print(name, results[name])

    grid = GridSearchCV(
        build_pipeline(HistGradientBoostingRegressor(random_state=RANDOM_STATE)),
        param_grid={
            "model__learning_rate": [0.05, 0.1, 0.2],
            "model__max_iter": [200, 400],
            "model__max_leaf_nodes": [15, 31, 63],
        },
        cv=5,
        scoring="r2",
        n_jobs=-1,
    )
    grid.fit(X_train, y_train)
    best = grid.best_estimator_
    pred = best.predict(X_test)
    tuned = {
        "R2": round(float(r2_score(y_test, pred)), 4),
        "MAE": round(float(mean_absolute_error(y_test, pred)), 1),
        "best_params": {k.split("__")[-1]: v for k, v in grid.best_params_.items()},
        "cv_best_R2": round(float(grid.best_score_), 4),
    }
    print("Tuned HistGradientBoosting", tuned)

    # 한계 확인: 학습에 한 번도 나오지 않은 작가의 작품만 모아 평가
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=RANDOM_STATE)
    tr_idx, te_idx = next(gss.split(X, y, groups=df["artist"]))
    unseen = build_pipeline(HistGradientBoostingRegressor(random_state=RANDOM_STATE, **{k: v for k, v in tuned["best_params"].items()}))
    unseen.fit(X.iloc[tr_idx], y.iloc[tr_idx])
    up = unseen.predict(X.iloc[te_idx])
    tuned["unseen_artist_R2"] = round(float(r2_score(y.iloc[te_idx], up)), 4)
    tuned["unseen_artist_MAE"] = round(float(mean_absolute_error(y.iloc[te_idx], up)), 1)
    print("처음 보는 작가 기준:", tuned["unseen_artist_R2"], tuned["unseen_artist_MAE"])

    names = ["선형회귀", "결정트리", "랜덤포레스트", "HGB", "HGB(튜닝)"]
    r2s = [results[n]["R2"] for n in results] + [tuned["R2"]]
    plt.figure(figsize=(8, 4))
    bars = plt.bar(names, r2s, color=["#8172B2"] * 4 + ["#C44E52"])
    plt.ylim(min(r2s) - 0.05, 1.0)
    plt.axhline(0.8, color="gray", linestyle="--", label="목표 R2=0.8")
    for b, v in zip(bars, r2s):
        plt.text(b.get_x() + b.get_width() / 2, v + 0.003, f"{v:.3f}", ha="center")
    plt.ylabel("R2 (test)")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig("report_assets/model_compare.png", dpi=130)
    plt.close()

    plt.figure(figsize=(5, 5))
    plt.scatter(y_test, pred, s=3, alpha=0.3, color="#4C72B0")
    lim = [y_test.min(), y_test.max()]
    plt.plot(lim, lim, color="red", linewidth=1)
    plt.xlabel("실제 제작 연도")
    plt.ylabel("예측 제작 연도")
    plt.title("실제 vs 예측 (테스트 데이터)")
    plt.tight_layout()
    plt.savefig("report_assets/actual_vs_pred.png", dpi=130)
    plt.close()

    joblib.dump(best, MODEL_PATH)
    counts = df["artist"].value_counts()
    with open("artists.json", "w", encoding="utf-8") as f:
        json.dump(counts.index.tolist(), f, ensure_ascii=False)
    stats = {
        "data": info,
        "n_train": len(X_train),
        "n_test": len(X_test),
        "comparison": results,
        "tuned": tuned,
        "year_describe": {k: round(float(v), 1) for k, v in df["year"].describe().items()},
        "medium_counts": df["medium_group"].value_counts().to_dict(),
        "top_artists": counts.head(5).to_dict(),
    }
    with open("metrics.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(f"저장 완료: {MODEL_PATH}")


if __name__ == "__main__":
    main()
