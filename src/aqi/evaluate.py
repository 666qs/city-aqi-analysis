"""评估层：统一的误差指标与分组评估，保证模型间可比。"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def mape(y_true, y_pred) -> float:
    """平均绝对百分比误差；分母加 1 防止浓度接近 0 时爆炸。"""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs((y_true - y_pred) / (np.abs(y_true) + 1.0))) * 100)


def regression_metrics(y_true, y_pred) -> dict[str, float]:
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return {
        "mae": round(float(mean_absolute_error(y_true, y_pred)), 4),
        "rmse": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 4),
        "r2": round(float(r2_score(y_true, y_pred)), 4),
        "mape_pct": round(mape(y_true, y_pred), 4),
        "n": int(len(y_true)),
    }


def per_city_metrics(meta: pd.DataFrame, y_true, y_pred) -> pd.DataFrame:
    """分城市误差：用于说明模型在气候差异大的城市间是否稳定。"""
    frame = pd.DataFrame(
        {"city": meta["city"].to_numpy(), "y_true": np.asarray(y_true), "y_pred": np.asarray(y_pred)}
    )
    rows = []
    for city, part in frame.groupby("city", sort=False):
        m = regression_metrics(part["y_true"], part["y_pred"])
        m["city"] = city
        rows.append(m)
    out = pd.DataFrame(rows)[["city", "n", "mae", "rmse", "r2", "mape_pct"]]
    return out.sort_values("mae").reset_index(drop=True)


def tolerance_hit_rate(y_true, y_pred, tol: float = 10.0) -> float:
    """业务口径：预测值与实测差在 ±tol μg/m³ 以内的比例。"""
    y_true = np.asarray(y_true, dtype=float)
    y_pred = np.asarray(y_pred, dtype=float)
    return float(np.mean(np.abs(y_true - y_pred) <= tol))
