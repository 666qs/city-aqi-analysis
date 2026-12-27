"""建模层：时间序列切分、基线对比、随机森林回归与分类。"""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import TimeSeriesSplit

from . import config, evaluate


def time_split(meta: pd.DataFrame, test_ratio: float = config.TEST_RATIO) -> tuple[np.ndarray, np.ndarray]:
    """按时间切分：末尾 test_ratio 比例的时间点为测试集，绝不随机打乱。"""
    times = pd.to_datetime(meta["time"])
    cutoff = times.quantile(1 - test_ratio)
    train_mask = (times <= cutoff).to_numpy()
    test_mask = ~train_mask
    return train_mask, test_mask


def _persistence(X: pd.DataFrame) -> np.ndarray:
    """持续性基线：直接拿 t 时刻的 PM2.5 当作 t+1 的预测。"""
    return X["pm25_lag1"].to_numpy(dtype=float)


def _linear(X_train, y_train, X_test) -> np.ndarray:
    model = LinearRegression()
    model.fit(X_train, y_train)
    return model.predict(X_test)


def train_random_forest(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    params: config.RFParams | None = None,
) -> tuple[RandomForestRegressor, list[dict]]:
    """训练随机森林，同时用 TimeSeriesSplit 给出交叉验证误差。"""
    params = params or config.RFParams()
    model = RandomForestRegressor(**asdict(params))
    model.fit(X_train, y_train)

    tscv = TimeSeriesSplit(n_splits=config.CV_SPLITS)
    folds = []
    X_arr = X_train.to_numpy(dtype=float)
    y_arr = y_train.to_numpy(dtype=float)
    for i, (tr, va) in enumerate(tscv.split(X_arr), start=1):
        fold_model = RandomForestRegressor(**asdict(params))
        fold_model.fit(X_arr[tr], y_arr[tr])
        pred = fold_model.predict(X_arr[va])
        m = evaluate.regression_metrics(y_arr[va], pred)
        m["fold"] = i
        folds.append(m)
    return model, folds


def train_aqi_classifier(X_train, y_train_levels, params: config.RFParams | None = None):
    """AQI 等级分类（优/良/轻度…），用于"是否超标"这类离散决策场景。"""
    params = params or config.RFParams(n_estimators=150)
    clf = RandomForestClassifier(**asdict(params))
    clf.fit(X_train, y_train_levels)
    return clf


def feature_importance(model: RandomForestRegressor, feature_names: list[str], top: int = 20) -> pd.DataFrame:
    imp = pd.DataFrame(
        {"feature": feature_names, "importance": model.feature_importances_}
    ).sort_values("importance", ascending=False)
    imp["cum_importance"] = imp["importance"].cumsum()
    return imp.head(top).reset_index(drop=True)


def run(
    X: pd.DataFrame,
    y: pd.Series,
    meta: pd.DataFrame,
    params: config.RFParams | None = None,
    out_dir: Path | None = None,
) -> dict:
    """完整建模流程：切分 -> 三组模型 -> 指标对比 -> 落盘。"""
    out_dir = out_dir or config.RESULTS
    out_dir.mkdir(parents=True, exist_ok=True)

    train_mask, test_mask = time_split(meta)
    X_train, y_train = X.loc[train_mask], y.loc[train_mask]
    X_test, y_test = X.loc[test_mask], y.loc[test_mask]
    meta_test = meta.loc[test_mask].reset_index(drop=True)

    model, folds = train_random_forest(X_train, y_train, params)
    pred_rf = model.predict(X_test)
    pred_lin = _linear(X_train, y_train, X_test)
    pred_base = _persistence(X_test)

    results = {
        "random_forest": evaluate.regression_metrics(y_test, pred_rf),
        "linear_regression": evaluate.regression_metrics(y_test, pred_lin),
        "persistence": evaluate.regression_metrics(y_test, pred_base),
    }
    results["random_forest"]["hit_rate_10"] = round(evaluate.tolerance_hit_rate(y_test, pred_rf, 10), 4)
    results["cv_folds"] = folds
    results["cv_mean"] = {
        k: round(float(np.mean([f[k] for f in folds])), 4) for k in ("mae", "rmse", "r2")
    }
    results["split"] = {
        "train_rows": int(train_mask.sum()),
        "test_rows": int(test_mask.sum()),
        "train_end": str(pd.to_datetime(meta_train_time(meta, train_mask))),
        "test_start": str(meta_test["time"].min()),
    }
    results["n_features"] = int(X.shape[1])
    results["params"] = asdict(params or config.RFParams())

    imp = feature_importance(model, list(X.columns), top=25)
    results["top_features"] = imp.head(10).to_dict(orient="records")

    per_city = evaluate.per_city_metrics(meta_test, y_test, pred_rf)

    joblib.dump(model, out_dir / "rf_pm25.joblib")
    (out_dir / "metrics.json").write_text(
        json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    imp.to_csv(out_dir / "feature_importance.csv", index=False, encoding="utf-8-sig")
    per_city.to_csv(out_dir / "per_city_metrics.csv", index=False, encoding="utf-8-sig")

    pred_frame = meta_test.copy()
    pred_frame["y_true"] = y_test.to_numpy()
    pred_frame["y_pred_rf"] = pred_rf
    pred_frame["y_pred_persistence"] = pred_base
    pred_frame.to_csv(out_dir / "predictions_test.csv", index=False, encoding="utf-8-sig")

    return {
        "metrics": results,
        "importance": imp,
        "per_city": per_city,
        "predictions": pred_frame,
        "model": model,
    }


def meta_train_time(meta: pd.DataFrame, train_mask: np.ndarray) -> pd.Timestamp:
    return pd.to_datetime(meta.loc[train_mask, "time"]).max()
